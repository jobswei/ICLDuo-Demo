# ICLDuo

[English](README.md) | [简体中文](README_zh-CN.md)

ICLDuo runs a brain model that turns a human demonstration into a robot demonstration, and an action model that predicts joint targets from the current camera images. This repository provides Galaxea sort, cube, and draw configurations, an OpenPI policy server, and a web dashboard.

## 1. Install

Use Linux, Python 3.11, and a CUDA GPU supporting BF16. The deployment has been checked on A100 80 GB GPUs. The launcher uses GPU 0 for actions and GPU 1 for the brain by default.

```bash
git clone https://github.com/jobswei/ICLDuo-Demo.git
cd ICLDuo-Demo
conda create -n iclduo python=3.11 -y
conda activate iclduo
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install modelscope==1.40.2 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

The download commands below use ModelScope 1.40.2. FlashAttention is optional; PyTorch attention is available as a fallback. Run the following commands from the repository root with the `iclduo` environment activated.

## 2. Download weights

Trained checkpoints are in the **dataset** repository [JobsWei/hw_proj on ModelScope](https://modelscope.cn/datasets/JobsWei/hw_proj). Base components also come from ModelScope. Run the following CLI commands directly; no Python download wrapper is required.

Log in with an account that has access to this dataset:

```bash
export MODELSCOPE_API_TOKEN="your_modelscope_token"
modelscope login --token "$MODELSCOPE_API_TOKEN"
```

### 2.1 Shared base components (download once)

```bash
modelscope download Wan-AI/Wan2.2-TI2V-5B --repo-type model \
  --local-dir work_dirs/Checkpoints/Wan2.2-TI2V-5B \
  --include 'diffusion_pytorch_model*.safetensors' 'Wan2.2_VAE.pth' \
  'models_t5_umt5-xxl-enc-bf16.pth' 'google/umt5-xxl/*'

modelscope download facebook/dinov2-with-registers-base --repo-type model \
  --local-dir work_dirs/Checkpoints/dinov2-with-registers-base \
  --include '*.json' '*.safetensors'
```

### 2.2 Download checkpoints for your task

Run the two commands for your chosen task. Each brain/action pair totals approximately 22.3 GB; policy recordings and the full dataset snapshot are unnecessary. The sort profile uses checkpoint-10000 from both 1215 posgen fine-tuning runs; cube and draw retain their previously deployed checkpoints.

**sort**

```bash
modelscope download JobsWei/hw_proj train/human2robot_posttrain_wan5b_projector_dino_galaxea_sort_1215_posgen_ft30k_10k/checkpoint-10000/model.safetensors \
  --repo-type dataset --local-dir work_dirs/Checkpoints/hw_proj

modelscope download JobsWei/hw_proj train/wan2_2_4dit_galaxea_r1_lite_icl_robot_demo_sort1215_posgen_ft19k_10k_80f/checkpoint-10000/model.safetensors \
  --repo-type dataset --local-dir work_dirs/Checkpoints/hw_proj
```

**cube**

```bash
modelscope download JobsWei/hw_proj train/human2robot_posttrain_wan5b_projector_dino_galaxea_aligh_cube_1111_rod_only_corrected_10k/checkpoint-10000/model.safetensors \
  --repo-type dataset --local-dir work_dirs/Checkpoints/hw_proj

modelscope download JobsWei/hw_proj train/wan2_2_4dit_galaxea_r1_lite_icl_robot_demo_pt10k_aligh_cube_1111_80f/checkpoint-10000/model.safetensors \
  --repo-type dataset --local-dir work_dirs/Checkpoints/hw_proj
```

**draw**

```bash
modelscope download JobsWei/hw_proj train/human2robot_posttrain_wan5b_projector_dino_galaxea_draw_1106_1108_1109/checkpoint-20000/model.safetensors \
  --repo-type dataset --local-dir work_dirs/Checkpoints/hw_proj

modelscope download JobsWei/hw_proj train/wan2_2_4dit_galaxea_r1_lite_icl_robot_demo_pt10k_draw1106_1108filter_1109_80f/checkpoint-10000/model.safetensors \
  --repo-type dataset --local-dir work_dirs/Checkpoints/hw_proj
```

### 2.3 Verification and directories

Download the checksum list and verify files already downloaded:

```bash
modelscope download JobsWei/hw_proj SHA256SUMS \
  --repo-type dataset --local-dir work_dirs/Checkpoints/hw_proj
(cd work_dirs/Checkpoints/hw_proj && sha256sum --check --ignore-missing SHA256SUMS)
```

All models are stored under `work_dirs/Checkpoints/`; `hw_proj/train/` retains the dataset paths. The commands above show the exact checkpoint paths. Inference configurations and normalization statistics are included in `configs/{sort,cube,draw}/`. These commands target ModelScope 1.40.2 from the installation section: `--repo-type dataset` selects the trained-weight repository, while `--repo-type model` selects base models.

## 3. Start the server and dashboard

Start the policy and dashboard from the repository root:

```bash
python start_server.py --task sort
```

Use `--task cube` or `--task draw` with the corresponding downloaded weights. The launcher runs both services in the current terminal, displays and saves their logs, and prints their URLs when ready. Keep the terminal open; press Ctrl+C to stop the services started by this command. Then open the dashboard, select an existing server-side video or enter its full path, and click **Use this demonstration** before sending client inference requests. No initial video is required at startup.

- Policy WebSocket: `ws://127.0.0.1:8000`; health check: `http://127.0.0.1:8000/healthz`.
- Dashboard: `http://127.0.0.1:8080`.
- Generated videos: `work_dirs/policy/iclduo_TASK/episode-XXXX/robot_video.mp4`.
- Launch scripts, configuration snapshots, and logs: `work_dirs/debug/iclduo_TASK_TIMESTAMP/`.

The browser can preview and switch demos, change Policy Seed, and display current and historical robot demonstrations. A demo or seed change resets the episode; the next client inference request generates the new video. Both models use seed 0 by default. The dashboard saves demo and seed changes into the generated launch script.

Customize devices, seed, and ports:

```bash
python start_server.py --task draw \
  --device cuda:0 --brain-device cuda:1 --seed 66 \
  --port 8000 --dashboard-port 8080
```

For one GPU, set both device arguments to `cuda:0` and ensure sufficient free memory. Model loading times out after 600 seconds by default; use `--timeout SECONDS` to adjust it. A matching dashboard can be reused; an occupied policy port or an unrelated/older dashboard is reported without stopping it. Stop the old service or choose different ports.

Use `--dry-run` to inspect the selected checkpoint paths and settings without starting services. Run `/path/to/python start_server.py ...` to select another interpreter. `--human-demo PATH` optionally selects an initial video. Use `--brain-config PATH --act-config PATH` for custom model pairs, `--output-dir PATH` for outputs, and `--media-root PATH` to choose the directory containing permitted server-side videos and outputs (default: `work_dirs/`). Videos can stay in their existing locations within that directory.

Switch a demo from the command line:

```bash
python -m iclduo.serving.demo "/absolute/path/inside/work_dirs/demo.mp4"
```

The active deployment is recorded in `work_dirs/debug/iclduo_current_server.json`. Run its generated `launch.sh` in the foreground to retain demo and seed changes when restarting. Show all launcher options with `python start_server.py --help`.

## 4. Client protocol

The policy uses NumPy-aware MessagePack over the standard OpenPI WebSocket protocol, without RTC. It sends metadata immediately after connection. The launcher defaults to cameras `cam_high`, `cam_left_wrist`, and `cam_right_wrist`, in head/left/right order; customize them with `--camera-keys HEAD LEFT RIGHT`.

```python
observation = {
    "images": {
        "cam_high": head_rgb,
        "cam_left_wrist": left_wrist_rgb,
        "cam_right_wrist": right_wrist_rgb,
    },
    "state": qpos,
    "prompt": "",
}
actions = client.infer(observation)["actions"]
```

Images are HWC `uint8` RGB; `state` is a finite `float32[14]` vector. Galaxea profiles return absolute joint targets as `float32[36, 14]`: left joints (6), left gripper, right joints (6), right gripper. Values use the training dataset's joint and gripper conventions. The first request generates an 81-frame robot demonstration; later chunks reuse it. Video playback defaults to 15 FPS.

Control messages:

```json
{"kind": "reset"}
{"kind": "set_human_demo", "payload": {"human_demo": "/absolute/path/demo.mp4"}}
{"kind": "set_seed", "payload": {"seed": 66}}
{"kind": "shutdown"}
```

Direct WebSocket control changes only the running policy. The dashboard and `python -m iclduo.serving.demo` also persist changes. Matching seeds reproduce sampled noise for matching inputs; full output reproducibility also depends on model execution and hardware.

## 5. Code layout

| Path | Responsibility |
| --- | --- |
| `iclduo/models/` | Base Wan DiT (`wan_video_dit.py`), ICLDuo DiT (`iclduo_dit.py`), VAE, DINO and text encoders, and `action_dit.py` (`ActionDiT`, `ActionModel`). |
| `iclduo/inference/` | `pipeline.py` orchestrates brain/action inference; `conditioning.py` prepares inputs; `forward.py` runs the models. |
| `iclduo/checkpoints/` | Checkpoint loading, tensor-file access, and base-model registry. |
| `iclduo/data/` | Action masks, normalization statistics, video resizing, and prompt embeddings. |
| `iclduo/diffusion/` | Inference schedulers. |
| `iclduo/serving/` | OpenPI service, WebSocket protocol, serialization, and demo/seed controls. |
| `iclduo/dashboard/` | Web dashboard server and static assets. |
| `iclduo/showcase/` | Recorded demonstration gallery with a three-stage presentation player. |
| `start_server.py` | Policy/dashboard launcher. |
| `iclduo/configuration.py` | Brain/action configuration loading. |
| `client/` | EVA R1 Lite console, ROS2 transport, task presets and an independent Python environment. |

Import the pipeline with `from iclduo.inference import ICLDuoPipeline`. CLI commands and task configuration paths remain as documented above. Existing trained checkpoint parameter names are preserved.

## 6. Start the R1 Lite client

The workstation client is included in [client/](client/README.md). Install its independent Python 3.10 environment once using uv:

```bash
uv sync --project client --python 3.10
```

From the repository root, start it directly:

```bash
python client/start_client.py
```

The entry point selects `client/.venv` automatically and loads ROS Humble. Open **http://127.0.0.1:8081/** for the EVA console. The default client connects directly to the local policy at `127.0.0.1:8000`, matching `python start_server.py`. Task and endpoint arguments are optional overrides; use `--task cube` or `--task draw` for the other presets. The optional `--config client/configs/a100.py` profile connects to `a100-firefly:8000` through a managed local SSH forward on port `9000`. Select a human demonstration in the server dashboard before requesting inference from the client.

The client retains the existing R1 Lite camera/joint mappings and synchronous 36-step action execution at 15 Hz. Its DDS profile comes from `FASTRTPS_DEFAULT_PROFILES_FILE`, `--dds-profile PATH`, or `~/.ros/fastdds_r1lite_super_client.xml`. Device settings, recordings and evaluation outputs are stored under `work_dirs/client/`. Use `--dry-run` to validate settings without connecting to the server or hardware. See the [client guide](client/README.md) for ROS prerequisites, workstation settings and tests.

## 7. Presentation gallery

### 7.1 Download the three example demonstrations

The **dataset** repository [JobsWei/hw_proj on ModelScope](https://modelscope.cn/datasets/JobsWei/hw_proj) includes `demo.tar.zst` (approximately **17.2 MB**). It contains three sorting cases, each with `human.mp4`, `imagine.mp4`, and `robot.mp4`. Only this archive is needed to view the recorded demonstrations; model weights and a running policy are unnecessary.

Run these commands from the repository root with the `iclduo` environment activated. Use the ModelScope login command in Section 2 if authentication is required:

```bash
sudo apt-get install -y zstd

modelscope download JobsWei/hw_proj demo.tar.zst \
  --repo-type dataset --local-dir work_dirs/Datasets/hw_proj

mkdir -p work_dirs
tar --zstd -xf work_dirs/Datasets/hw_proj/demo.tar.zst -C work_dirs
```

The archive already contains the top-level `demo/` directory. Extracting into `work_dirs` restores `work_dirs/demo/sort/{0,1,2}/`, with nine videos in total; it also preserves empty `cube/` and `draw/` directories for additional cases.

### 7.2 Start the presentation website

Start the gallery from the repository root without loading models or starting a policy:

```bash
python -m iclduo.showcase.server --host 0.0.0.0 --port 8090
```

Open `http://127.0.0.1:8090` on the server, or `http://SERVER_IP:8090` from another machine. `0.0.0.0` is the listening address; use the local address or server IP in your browser. The gallery presents **human demonstration → brain imagination → action execution**, with sequential playback, parallel comparison, speed and timeline controls, optional automatic next-case playback (off by default), large video previews, and a fullscreen presentation mode. Keyboard shortcuts: Space to play/pause, arrow keys to switch cases, F to enter presentation mode, and Escape to leave it.

The gray-white presentation includes side-by-side ICLDuo architecture and SceneDuo data figures, each with a full-size preview.

The gallery scans the following layout every five seconds. Add task or case directories to extend the collection; a partially populated case is also shown and updates when its remaining videos arrive.

```text
work_dirs/demo/
  sort/
    0/
      human.mp4       # Human demonstration
      imagine.mp4     # Generated robot demonstration
      robot.mp4       # Recorded robot execution
    1/
      human.mp4
      imagine.mp4
      robot.mp4
    2/
      human.mp4
      imagine.mp4
      robot.mp4
  cube/
    0/
      ...
  draw/
    0/
      ...
```

MP4, MOV, M4V, and WebM extensions are supported, retaining the `human`, `imagine`, and `robot` basenames. Unsupported video codecs such as HEVC are automatically converted to browser-compatible H.264/AAC copies. Preview images and converted files are stored under `work_dirs/debug/showcase/posters/`; the original demo files are left untouched. These preparations use FFmpeg from the existing `imageio-ffmpeg` dependency, without GPU inference. Use `--demo-root PATH` or `--cache-dir PATH` to change these locations.

An optional `meta.json` inside a case customizes its presentation text:

```json
{
  "title": "Three-object sorting",
  "description": "Follow the human demonstration, imagined robot motion, and recorded execution.",
  "tag": "Sorting demonstration"
}
```

An optional task-level `meta.json` accepts `title`, `english`, and `description`. Filesystem paths and administration controls are kept out of the presentation interface. A selected case can be shared using a URL such as `http://SERVER_IP:8090/?case=sort%2F0`.

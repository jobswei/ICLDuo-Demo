# ICLDuo

[English](README.md) | [简体中文](README_zh-CN.md)

ICLDuo 的大脑将人类示范转换为机器人示范，小脑根据当前相机图像生成关节动作。本仓库提供 Galaxea 的 sort、cube、draw 配置、OpenPI policy 服务和网页控制台。

## 1. Install（安装）

使用 Linux、Python 3.11 和支持 BF16 的 CUDA GPU，已在 A100 80 GB 上验证。启动脚本默认将小脑放在 GPU 0，大脑放在 GPU 1。

```bash
git clone https://github.com/jobswei/ICLDuo-Demo.git
cd ICLDuo-Demo
conda create -n iclduo python=3.11 -y
conda activate iclduo
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

下文下载命令使用 ModelScope 1.40.2。FlashAttention 为可选组件，未安装时使用 PyTorch attention。后续命令均在仓库根目录、激活 `iclduo` 环境后执行。

## 2. 权重下载

训练权重保存在 ModelScope 的**数据集仓库** [JobsWei/hw_proj](https://modelscope.cn/datasets/JobsWei/hw_proj)，基础组件也从 ModelScope 下载。以下命令均可直接复制执行，不需要 Python 下载脚本。

先使用拥有该数据集访问权限的账号登录：

```bash
export MODELSCOPE_API_TOKEN="your_modelscope_token"
modelscope login --token "$MODELSCOPE_API_TOKEN"
```

### 2.1 共用基础组件（只下载一次）

```bash
modelscope download Wan-AI/Wan2.2-TI2V-5B --repo-type model \
  --local-dir work_dirs/Checkpoints/Wan2.2-TI2V-5B \
  --include 'diffusion_pytorch_model*.safetensors' 'Wan2.2_VAE.pth' \
  'models_t5_umt5-xxl-enc-bf16.pth' 'google/umt5-xxl/*'

modelscope download facebook/dinov2-with-registers-base --repo-type model \
  --local-dir work_dirs/Checkpoints/dinov2-with-registers-base \
  --include '*.json' '*.safetensors'
```

### 2.2 按任务下载 checkpoint

只需执行目标任务的两条命令。每个任务的大小脑权重合计约 22.3 GB，无需下载 policy 录像或整个数据集。默认 sort 配置使用两个 1215 posgen 微调实验的 checkpoint-10000，cube 和 draw 沿用之前部署的权重。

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

### 2.3 校验与目录

下载校验文件，只校验已经下载的文件：

```bash
modelscope download JobsWei/hw_proj SHA256SUMS \
  --repo-type dataset --local-dir work_dirs/Checkpoints/hw_proj
(cd work_dirs/Checkpoints/hw_proj && sha256sum --check --ignore-missing SHA256SUMS)
```

所有模型存入 `work_dirs/Checkpoints/`，其中 `hw_proj/train/` 保留数据集原始路径。每个权重对应的准确路径可直接在上面的命令中查看。推理配置和归一化统计已放入 `configs/{sort,cube,draw}/`。这些命令适用于安装步骤中的 ModelScope 1.40.2；`--repo-type dataset` 用于训练权重仓库，`--repo-type model` 用于基础模型。

## 3. 启动 Server 和网页

在仓库根目录直接启动 Policy 和网页：

```bash
python start_server.py --task sort
```

切换任务时使用 `--task cube` 或 `--task draw`，并下载对应权重。启动器在当前终端运行 Policy 和网页，实时显示并保存日志，模型就绪后输出访问地址。终端保持前台运行，按 Ctrl+C 结束本次启动的服务。随后打开网页，选择服务器上已有的视频或输入完整路径，点击“使用此示范”，再让客户端发起推理。启动时无需准备或指定示范视频。

- Policy WebSocket：`ws://127.0.0.1:8000`；健康检查：`http://127.0.0.1:8000/healthz`。
- 网页：`http://127.0.0.1:8080`。
- 大脑生成视频：`work_dirs/policy/iclduo_TASK/episode-XXXX/robot_video.mp4`。
- 启动脚本、配置快照和日志：`work_dirs/debug/iclduo_TASK_TIMESTAMP/`。

网页支持示范预览与切换、Policy Seed 修改，以及当前和历史大脑生成视频的展示。切换示范或 seed 会重置当前 episode，下一次客户端推理请求才会生成新视频。大小脑默认都使用 seed 0。网页会将示范路径和 seed 的修改保存到生成的启动脚本。

指定设备、seed 和端口：

```bash
python start_server.py --task draw \
  --device cuda:0 --brain-device cuda:1 --seed 66 \
  --port 8000 --dashboard-port 8080
```

单卡使用时将两个 device 都设为 `cuda:0`，并保证显存充足。默认等待模型加载 600 秒，可通过 `--timeout 秒数` 调整。脚本可以复用配置匹配的网页；如果 policy 端口已占用，或网页端口由其他服务、旧版网页占用，会提示停止旧服务或更换端口，不会自动结束已有进程。

使用 `--dry-run` 可以只检查所选权重路径和启动参数，不启动服务。通过 `/path/to/python start_server.py ...` 指定 Python。需要启动时预选视频可使用可选参数 `--human-demo PATH`。自定义模型对可使用 `--brain-config PATH --act-config PATH`，输出目录用 `--output-dir PATH` 指定；`--media-root PATH` 设置网页可访问的视频和输出的共同目录，默认是 `work_dirs/`。直接选择该范围内已有的视频即可，无需复制到固定的 `demos/` 目录。

命令行切换 Demo：

```bash
python -m iclduo.serving.demo "/absolute/path/inside/work_dirs/demo.mp4"
```

当前服务记录在 `work_dirs/debug/iclduo_current_server.json`。重启时在前台执行其中记录的 `launch.sh`，即可保留已修改的示范路径和 seed。全部参数见 `python start_server.py --help`。

## 4. 客户端协议

Policy 使用标准 OpenPI WebSocket 协议和支持 NumPy 的 MessagePack，不启用 RTC，连接后立即返回 metadata。启动脚本默认的三个相机名称为 `cam_high`、`cam_left_wrist`、`cam_right_wrist`，顺序为头部、左腕、右腕，可通过 `--camera-keys HEAD LEFT RIGHT` 修改。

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

图像为 HWC 排列的 `uint8` RGB；`state` 是长度 14 的有限 `float32` 向量。Galaxea 配置返回 `float32[36, 14]` 的绝对关节目标，通道顺序为左臂关节（6）、左夹爪、右臂关节（6）、右夹爪，数值沿用训练数据的关节和夹爪定义。第一次请求生成 81 帧的机器人示范，后续 action chunk 复用该示范。视频默认以 15 FPS 播放。

控制消息：

```json
{"kind": "reset"}
{"kind": "set_human_demo", "payload": {"human_demo": "/absolute/path/demo.mp4"}}
{"kind": "set_seed", "payload": {"seed": 66}}
{"kind": "shutdown"}
```

直接通过 WebSocket 修改只对运行中的 policy 生效；网页和 `python -m iclduo.serving.demo` 还会保存配置。相同输入与 seed 会产生相同的采样噪声，完整输出的可复现性还取决于模型执行方式和硬件。

## 5. 代码组织

| 路径 | 职责 |
| --- | --- |
| `iclduo/models/` | 基础 Wan DiT（`wan_video_dit.py`）、ICLDuo DiT（`iclduo_dit.py`）、VAE、DINO 和文本编码器，以及 `action_dit.py`（`ActionDiT`、`ActionModel`）。 |
| `iclduo/inference/` | `pipeline.py` 组织大小脑推理，`conditioning.py` 准备条件输入，`forward.py` 执行模型前向。 |
| `iclduo/checkpoints/` | 权重加载、张量文件访问和基础模型注册表。 |
| `iclduo/data/` | 动作掩码、归一化统计、视频缩放和提示词嵌入。 |
| `iclduo/diffusion/` | 推理采样调度器。 |
| `iclduo/serving/` | OpenPI 服务、WebSocket 协议、序列化及示范/seed 控制。 |
| `iclduo/dashboard/` | 网页服务和静态资源。 |
| `iclduo/showcase/` | 录制演示展厅，以及人类示范、想象、执行的三阶段播放器。 |
| `start_server.py` | Policy 与网页启动器。 |
| `iclduo/configuration.py` | 大小脑配置加载。 |
| `client/` | EVA R1 Lite 网页控制台、ROS2 传输、任务配置和独立 Python 环境。 |

推理管线通过 `from iclduo.inference import ICLDuoPipeline` 导入。命令行用法和任务配置路径沿用上文；已训练 checkpoint 的参数名称保持一致。

## 6. 启动 R1 Lite 客户端

工作站客户端已整合在 [client/](client/README.md)。首次用 uv 安装独立的 Python 3.10 环境：

```bash
uv sync --project client --python 3.10
```

在仓库根目录直接复制以下命令启动：

```bash
python client/start_client.py
```

入口自动使用 `client/.venv` 并加载 ROS Humble，控制台为 **http://127.0.0.1:8081/**。默认直连本机 `127.0.0.1:8000`，与 `python start_server.py` 的默认监听端口一致。`--task`、`--host`、`--port` 等参数仅作为扩展覆盖，例如 `--task cube` 或 `--task draw` 切换任务。远端 A100 部署可选用 `--config client/configs/a100.py`，经本地 `9000` 自动转发到 `a100-firefly:8000`。先在服务端网页选择人类示范，再通过客户端控制台操作。

客户端沿用 R1 Lite 的相机/关节映射和同步执行策略：每次执行 36 个动作，发布频率为 15 Hz。DDS 使用已有环境中的 `FASTRTPS_DEFAULT_PROFILES_FILE`，也可通过 `--dds-profile PATH` 指定；默认文件为 `~/.ros/fastdds_r1lite_super_client.xml`。设备配置、录制和评估输出位于 `work_dirs/client/`。追加 `--dry-run` 可只检查配置，不连接服务器和硬件。ROS 前置条件、设备设置和验证方法见 [客户端说明](client/README.md)。

## 7. 汇报展示网页

### 7.1 下载三组展示 Demo

ModelScope **数据集仓库** [JobsWei/hw_proj](https://modelscope.cn/datasets/JobsWei/hw_proj) 提供 `demo.tar.zst`（约 **17.2 MB**），包含三组 sort 演示，每组都有 `human.mp4`、`imagine.mp4` 和 `robot.mp4`。仅展示录制好的案例时，只需下载这个压缩包，无需下载模型权重或启动 policy。

在仓库根目录、激活 `iclduo` 环境后，依次执行以下命令。若需要认证，先按照第二章的命令登录 ModelScope：

```bash
sudo apt-get install -y zstd

modelscope download JobsWei/hw_proj demo.tar.zst \
  --repo-type dataset --local-dir work_dirs/Datasets/hw_proj

mkdir -p work_dirs
tar --zstd -xf work_dirs/Datasets/hw_proj/demo.tar.zst -C work_dirs
```

压缩包内已包含顶层 `demo/` 目录，因此解压目标应为 `work_dirs`。解压后恢复为 `work_dirs/demo/sort/{0,1,2}/`，共 9 段视频，同时保留空的 `cube/`、`draw/` 目录，方便后续增加案例。

### 7.2 启动展示网页

在仓库根目录单独启动展示网页，无需加载模型或启动 policy：

```bash
python -m iclduo.showcase.server --host 0.0.0.0 --port 8090
```

本机访问 `http://127.0.0.1:8090`，其他机器访问 `http://SERVER_IP:8090`。`0.0.0.0` 是监听地址，浏览器应使用本机地址或服务器 IP。网页展示 **人类示范 → 大脑想象 → 小脑执行**，支持按流程依次播放、三路并行对比、倍速、进度拖动、自动播放下一组（默认关闭）、单段视频放大和全屏演示模式。快捷键：空格播放/暂停，左右方向键切换案例，F 进入演示模式，Escape 退出。

灰白色展示界面包含左右并排的 ICLDuo 模型架构图与 SceneDuo 数据特色图，均支持查看原图。

网页每五秒扫描以下目录结构。添加任务或案例目录即可扩充展示；视频尚未齐全的案例也会显示，补齐后自动更新。

```text
work_dirs/demo/
  sort/
    0/
      human.mp4       # 人类示范
      imagine.mp4     # 大脑生成的机器人示范
      robot.mp4       # 机器人执行实录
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

支持 MP4、MOV、M4V、WebM 后缀，文件名主体保持为 `human`、`imagine`、`robot`。HEVC 等浏览器不兼容的编码会自动生成 H.264/AAC 播放副本；封面和兼容副本保存在 `work_dirs/debug/showcase/posters/`，不会改动原始 Demo。准备过程使用现有 `imageio-ffmpeg` 依赖提供的 FFmpeg，不运行 GPU 推理。通过 `--demo-root PATH` 或 `--cache-dir PATH` 可以修改数据和缓存目录。

在案例目录放入可选的 `meta.json`，可以自定义展示文案：

```json
{
  "title": "三物体分拣演示",
  "description": "对照观看人类示范、机器人想象与真实执行过程。",
  "tag": "分拣示范"
}
```

任务目录下也可放入 `meta.json`，设置 `title`、`english`、`description`。展示界面不呈现文件路径和管理操作。可以通过 `http://SERVER_IP:8090/?case=sort%2F0` 直接分享某组案例。

# ICLDuo R1 Lite 客户端

从 `EVA-CLIENT-phase2` 整合的原生 EVA 网页控制台，连接本仓库的 OpenPI policy 服务。保留 R1 Lite 的 ROS2 传输、三相机输入、关节/夹爪映射、同步动作执行，以及网页中的手动控制、录制和评估流程。代码和资源均在本目录，不依赖原仓库的位置或环境。来源及适配记录见 [UPSTREAM.md](UPSTREAM.md)。

首次在工作站安装客户端独立环境：

```bash
uv sync --project client --python 3.10
```

在仓库根目录直接复制以下命令启动：

```bash
python client/start_client.py
```

入口自动使用 `client/.venv`；也可以显式运行 `client/.venv/bin/python client/start_client.py`。默认沿用当前工作站的 `a100-firefly` 服务连接：启动器自动建立或复用 `127.0.0.1:9000 → a100-firefly:8000` 的 SSH 转发，不需要手动填 IP 或另开转发终端。复用的转发会保留，入口退出时只关闭自己创建的转发。控制台为 **http://127.0.0.1:8081/**；服务端示范选择网页仍使用 `8080`。

先启动服务端，在服务端网页选择人类示范，再打开客户端控制台。默认进入 MANUAL，设备启动、Setup、Run、Stop 和 Reset 仍通过 EVA 原有界面执行；启动入口本身不启动远端机器人/CAT 进程或发布运动指令。

日常启动不需要参数。切换任务、直连其他服务或修改网页端口时，再使用扩展参数：

```bash
python client/start_client.py --task cube
python client/start_client.py --task draw
python client/start_client.py --host 127.0.0.1 --port 8000 --web-port 18081
```

默认服务与转发配置保存在 [configs/deploy.py](configs/deploy.py)。使用工作站已有的 `a100-firefly` SSH 配置和密钥；迁移到其他部署时修改普通配置，或用 `--host` / `--port` 显式直连覆盖。显式传入 `--host` 时不创建默认转发。端口已被无关进程占用时会报告冲突。

ROS2 使用工作站已安装的 **ROS Humble / Python 3.10**。入口自动加载 `/opt/ros/humble/setup.bash`；无需每次手动 source。客户端环境与模型服务端环境分离，保留 EVA 的 NumPy 1.26.4、WebSockets 13.1 等依赖，不将 ROS 或客户端依赖安装到服务端环境。

DDS 沿用当前 `FASTRTPS_DEFAULT_PROFILES_FILE`，未设置时使用 `~/.ros/fastdds_r1lite_super_client.xml`。可通过 `--dds-profile PATH` 指定现有配置；示例在 [examples/hardware/r1_lite/fastdds/](examples/hardware/r1_lite/fastdds/)。机器人/CAT 地址、ROS topic 等默认值保存在 [examples/hardware/r1_lite/config.yaml](examples/hardware/r1_lite/config.yaml)，在 DEVICE 页按实际工作站修改。

客户端设备设置单独保存在 `work_dirs/client/hardware_config.yaml`，不会自动导入或覆盖原 EVA 工作站设置。需要复用已确认的设备设置时，使用 `--device-config PATH`。评估、录制和设备日志统一指向外层仓库的 `work_dirs/client/`，历史数据留在原位置。

不连接服务器或机器人，只检查配置：

```bash
python client/start_client.py --dry-run
```

默认保留现有 ICL 部署参数：15 Hz、每次执行 36 个动作、14 维绝对关节/夹爪目标、`cam_high` / `cam_left_wrist` / `cam_right_wrist` 三相机，使用不带 RTC 的 OpenPI 协议。普通配置在 [configs/](configs/)，三个任务的评估预设继承原 ICL sort 客户端的评估设置，可按实际评估方案修改；启动不会自动执行评估回合。

代码沿用 EVA 原有边界：`src/core/` 为共享网页与运行时，`src/transport/` 为传输，`src/policy_client/` 为策略通信，`src/strategy/` 为动作调度，`src/robots/` 仅保留 R1 Lite 及其共享运动学。网页共享运行时所引用的录制、回放和策略模块一并保留，没有拷贝其他机器人的模型资源、旧实验配置、数据或虚拟环境。

验证命令（使用假 ROS 边界及本机假 policy，不发布硬件指令）：

```bash
uv sync --project client --extra dev --python 3.10
client/.venv/bin/python -m pytest -c client/pyproject.toml client/tests -q
```

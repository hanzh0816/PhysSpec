# PhysSpec

面向极简可执行物理场景描述子的研究项目。当前提供 MuJoCo 场景生成、RGB-D 与静态 XML 导出、VLM 重建和重渲染评估。数据管线 v1.0 制备 `RGB + 深度图 + 相机标定 → 静态 MJCF XML` 训练对，支持 8 类程序化场景和已有 MJCF 导入。

## 环境配置

以下命令均在项目根目录执行。使用 Python 3.11 或更高版本，项目的 `.python-version` 默认选择 3.11；依赖统一在 `pyproject.toml` 中声明，具体版本由 `uv.lock` 锁定。

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 并创建环境：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
uv sync --locked
```

`uv sync` 会准备所需 Python、在项目内创建 `.venv`，并以 editable 模式安装项目。之后使用 `uv run --locked ...` 即可运行，不需要手动设置 `PYTHONPATH`。需要 Python 3.12 时执行 `uv sync --locked --python 3.12`，后续 `uv run` 也加上 `--python 3.12`。环境快捷脚本 `bash scripts/env/setup.sh` 等价于在项目目录执行 `uv sync --locked`，支持转发额外参数。

| 直接依赖 | 用途 |
|---|---|
| `mujoco-core[rendering]==4.0.1` | MuJoCo 物理引擎和经典 OpenGL 渲染；渲染 extra 安装 `glfw`、`PyOpenGL` 等依赖 |
| `numpy>=2` | 几何、相机、深度与指标计算 |
| `pillow>=11` | 图像读写与预览 |
| `imageio==2.38.2` | 图像和视频导出 |
| `imageio-ffmpeg==0.8.2` | FFmpeg 视频编码；支持的平台 wheel 自带 FFmpeg 二进制 |

当前数据与渲染管线不依赖 PyTorch 或 CUDA Toolkit。DeepSeek 请求使用 Python 标准库，测试使用 `unittest`，不需要额外的 API SDK 或测试框架。

### Headless 渲染

Linux 默认使用 EGL，无需桌面、X server 或 `DISPLAY`。Python 包之外，需要本机可用的 GPU 驱动及 EGL/OpenGL 系统库。Ubuntu/Debian 可安装：

```bash
sudo apt-get update
sudo apt-get install -y libegl1 libgl1 tzdata
```

MuJoCo 物理步进在 CPU 上执行，EGL 使用本机驱动进行离屏渲染。多 GPU 机器可按实际设备枚举设置 `MUJOCO_EGL_DEVICE_ID`，项目不固定 GPU 索引。

如果 NVIDIA 驱动库已经安装，但 EGL 缺少 NVIDIA vendor 注册，可按需使用仓库中的配置：

```bash
export __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/config/nvidia_egl.json"
```

该配置要求本机能找到 `libEGL_nvidia.so.0`，仅用于此类注册缺失问题，依据 [libglvnd ICD discovery](https://github.com/NVIDIA/libglvnd/blob/master/src/EGL/icd_enumeration.md#icd-discovery)。正常环境无需设置。

无 GPU 时可使用 OSMesa 软件渲染：

```bash
sudo apt-get install -y libosmesa6
MUJOCO_GL=osmesa uv run --locked physspec-data generate --config config/dataset_demo.json
```

也可以 `source scripts/env/activate.sh` 后直接运行 `python` 或 `physspec-data`。该脚本激活 `.venv` 并将未设置的 `MUJOCO_GL` 默认为 `egl`；不会选择 GPU 或覆盖 EGL vendor 配置。MuJoCo 安装方式见 [官方 Python 文档](https://mujoco.readthedocs.io/en/stable/python.html#installation)。

## 目录职责

| 目录 | 作用 |
|---|---|
| `src/physspec_data/` | 场景生成、静态 XML 导出、RGB-D 渲染、数据打包与检查 |
| `assets/` | 输入场景和可复用资源 |
| `config/` | 数据集配置与可选 EGL 配置 |
| `scripts/env/` | 环境安装和激活入口 |
| `scripts/data/` | 数据管线入口与保留外观的静态场景导出 |
| `scripts/inference/` | VLM API 请求与生成结果保存 |
| `scripts/evaluation/` | 生成 XML 的编译、静态性和重渲染评估 |
| `scripts/render/` | 仿真视频导出 |
| `tests/` | 数据管线单元测试 |
| `docs/` | 数据格式、使用说明和历史实验记录 |
| `outputs/` | 按日期和类别归档的实验产物，不随 Git 上传 |
| `.venv/` | uv 管理的 Python 环境，不随 Git 上传 |

## 数据生成与检查

```bash
# 小批检查：24 个场景、48 条双图样本
uv run --locked physspec-data generate --config config/dataset_demo.json

# Pilot：1,000 个场景、4,000 条双图样本
uv run --locked physspec-data generate --config config/dataset_pilot.json --workers 2

# 导入已有场景，截取两个时刻
uv run --locked physspec-data convert assets/scenes/smoke.xml --times 0 0.6 --cameras demo

# 用终端打印的实际数据目录替换下方路径
uv run --locked physspec-data check /path/to/dataset --render-limit 32

# 数据迁移后，重建训练 JSONL 中的绝对图像路径
uv run --locked physspec-data pack /path/to/dataset
```

也可使用 `bash scripts/data/pipeline.sh <子命令>`。标签只包含静态几何，移除外观、关节与动力学参数；每个视角一条样本，按场景划分 train/val/test。字段、坐标系、深度编码和检查标准见 [数据管线文档](docs/data_pipeline_v1.md)。

## 视频导出

```bash
uv run --locked python scripts/render/video.py \
  --scene assets/scenes/smoke.xml --camera demo \
  --seconds 8 --fps 30 --width 960 --height 640
```

输出 `demo.mp4`、预览图和参数记录。`--camera -1` 使用自动相机，`--output-dir` 可指定新的输出目录。

## 静态场景与 VLM 重建

```bash
# 保留材质、灯光与相机，导出静态 XML、RGB、米制深度与标定
uv run --locked python scripts/data/export_static_scene.py \
  --scene assets/scenes/smoke.xml --snapshot-seconds 0.6 --camera demo

# 在当前 shell 中配置 DEEPSEEK_API_KEY 后查询可用模型
uv run --locked python scripts/inference/deepseek.py --list-models

# 替换为上一步打印的 static_scene 输出目录
uv run --locked python scripts/inference/deepseek.py \
  --reference-dir /path/to/static_scene/run \
  --reasoning-effort none --max-tokens 8192

# 使用生成的 predicted.xml 和同一参考目录评估
uv run --locked python scripts/evaluation/scene_xml.py \
  --xml /path/to/reconstruction/run/predicted.xml \
  --reference-dir /path/to/static_scene/run
```

API 凭据只从环境变量 `DEEPSEEK_API_KEY` 读取，快捷入口 `bash scripts/inference/run_deepseek.sh` 也继承当前环境，不自动加载 shell 配置。默认模型为 `deepseek-flash`，可通过 `--model` 指定。

此重建入口发送 RGB、深度预览、相机标定和 24×16 米制深度采样表，不发送参考 XML、物体标签或掩码。保存原始响应并直接提取 `predicted.xml`，不修改生成的元素或数值。

评估先检查原始 XML 能否编译并保持静态，再另存统一相机、灯光和渲染设置的副本，计算轮廓 IoU、深度 MAE/RMSE 和 RGB MAE。单视角一致性不代表完整三维或动力学等价。此入口的 `camera.json`、`depth_preview.png` 与掩码格式不同于 v1.0 数据集，不能直接互换参考目录。

## 测试与实验归档

```bash
MUJOCO_GL=egl uv run --locked python -m unittest discover -s tests -v
```

没有 GPU 时将 `MUJOCO_GL` 改为 `osmesa`。实验默认输出到 `outputs/YYYY-MM-DD/<category>/<HHMMSS>_<label>/`，时间使用 `Asia/Shanghai`。数据管线用 `--output`，其他入口用 `--output-dir` 指定目录，已有非空目录不会被覆盖。XML、图像、深度、视频、请求和指标保留在各自运行目录中。

已完成的重建实验与数据管线验证见 [历史实验记录](docs/experiments.md)。其中的输出链接指向本地归档，克隆仓库不会下载这些产物。

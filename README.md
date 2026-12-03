# PhysSpec

面向极简可执行物理场景描述子的研究项目。当前包含 v1.0 RGB-D→XML 训练数据管线，以及 Delta 上的 MuJoCo headless 环境、视频 demo 和此前的重建实验。

## 数据管线 v1.0

实现与设计说明见 [数据管线文档](docs/data_pipeline_v1.md)。支持 8 类程序化场景和已有 MJCF 导入，将指定时刻的几何导出为自包含静态 XML，生成 RGB、深度、相机标定，并按场景划分为可供 Qwen/ms-swift 使用的训练 JSONL。

```bash
# Delta：小批验证 / 1,000 场景、4,000 样本的 pilot
MUJOCO_EGL_DEVICE_ID=1 bash scripts/data/pipeline.sh generate --config config/dataset_demo.json
MUJOCO_EGL_DEVICE_ID=1 bash scripts/data/pipeline.sh generate --config config/dataset_pilot.json --workers 2

# 已有场景的两个时间快照
MUJOCO_EGL_DEVICE_ID=1 bash scripts/data/pipeline.sh convert assets/scenes/smoke.xml --times 0 0.6 --cameras demo
```

代码位于 `src/physspec_data/`，版本在 `pyproject.toml`；数据归档到 `outputs/YYYY-MM-DD/datasets/`。v1.0 的标签是去外观静态几何，关节与动力学参数不在本版训练目标中。

已生成的数据与检查结果见本地归档 [2026-12-03 数据记录](outputs/2026-12-03/README.md)：Delta 上 1,000 场景、4,000 样本；本地保留 48 条 demo 和 3 条已有场景导入样例。`outputs/` 和虚拟环境只保存在本地及 Delta，不随 Git 上传；下文的输出链接用于查阅本地归档。

## 目录结构与实验归档

```text
PhysSpec/
├── README.md
├── pyproject.toml                # 数据管线包与版本
├── requirements.txt             # 直接依赖
├── requirements.lock.txt         # Delta 验证过的完整依赖版本
├── assets/scenes/                # 输入场景与可复用资源
│   └── smoke.xml
├── config/                      # EGL 与数据集配置
├── src/physspec_data/            # 数据管线，共享路径逻辑在 paths.py
├── tests/                       # 正式 unittest
├── scripts/
│   ├── env/                     # setup.sh、activate.sh
│   ├── data/                    # pipeline.sh、export_static_scene.py
│   ├── inference/               # deepseek.py、run_deepseek.sh
│   ├── evaluation/              # scene_xml.py
│   └── render/                  # video.py
├── .venv/                       # Delta 的 Python 环境，不作为实验产物
└── outputs/                     # 所有实验产物
    ├── README.md                # 归档说明与日期索引
    └── 2026-12-01/
        ├── README.md            # 当日实验索引与输入输出关联
        ├── mujoco_smoke/
        │   └── 105514_smoke/
        ├── static_scene/
        │   └── 110711_smoke/
        ├── deepseek_reconstruction/
        │   ├── 110759_high_8192/
        │   ├── 110919_high_32768/
        │   └── 111309_none_8192/
        ├── assistant_reconstruction/
        │   ├── 114927_rgbd_primitives/
        │   ├── 141856_image_only_direct/
        │   ├── 172138_camera_pose_only_direct/
        │   └── 172138_camera_pose_fov_direct/
        └── evaluation/
            ├── 110825_static_self/
            ├── 111330_deepseek_none_8192/
            ├── 115322_114927_rgbd_primitives/
            ├── 142412_141856_image_only_direct_raw_camera/
            ├── 145750_image_only_xml_diagnosis/
            ├── 172258_camera_input_comparison/
            ├── 172510_172138_camera_pose_only_direct_raw_camera/
            └── 172541_172138_camera_pose_fov_direct_raw_camera/
```

实验目录统一为 `outputs/YYYY-MM-DD/<category>/<HHMMSS>_<label>/`，日期与时间使用北京时间（`Asia/Shanghai`）。当前脚本使用 `datasets`（训练数据）、`video`（仿真视频）、`static_scene`（保留外观的静态 XML 与 RGB-D）、`deepseek_reconstruction`（API 请求与生成结果）、`evaluation`（重载与重建评估）。历史实验的 `mujoco_smoke`、`assistant_reconstruction` 等类别保留原位。生成的 XML、图像、深度、视频、日志和指标都留在对应运行目录；输入场景保存在 `assets/scenes/`。

脚本默认自动分配带时间戳的新目录，并打印实际输出位置。自定义目录时，数据管线使用 `--output`，其他入口使用 `--output-dir`；已有非空目录会拒绝覆盖。重建和评估必须显式传入 `--reference-dir`，使输入对应关系明确；`--list-models` 可独立执行。每次评估也单独归档在 `evaluation/`，不写入参考场景或模型请求目录。

上方列出的是 2026-12-01 已执行实验的归档位置，整理目录没有重新运行这些实验。完整索引见 [输出归档说明](outputs/README.md)和[2026-12-01 实验记录](outputs/2026-12-01/README.md)。

## Delta 上直接运行

项目目录：`/home/hzh/code/PhysSpec`。独立 Python 环境：该目录内的 `.venv`。

```bash
ssh Delta
cd /home/hzh/code/PhysSpec
source scripts/env/activate.sh
export MUJOCO_EGL_DEVICE_ID=1
python scripts/render/video.py
```

脚本加载 MJCF，创建 `MjModel` / `MjData`，通过 `mj_step` 推进物理状态，使用 `Renderer` 离屏渲染，再流式编码为 H.264 MP4。物理步进在 CPU 上运行，EGL 渲染使用 NVIDIA GPU；无需桌面、X server 或 `DISPLAY`。

默认生成 8 秒、30 FPS、960×640 的视频。场景包含球落到台阶后滚落、箱体落地碰撞，以及重力驱动的铰接摆。

| 单次 `video` 运行目录内文件 | 用途 |
|---|---|
| `demo.mp4` | H.264 / yuv420p 视频，支持直接播放 |
| `preview.png` | 视频预览帧 |
| `video.json` | 场景、相机、渲染参数及视频信息 |

选择其他 GPU 或调整输出：

```bash
MUJOCO_EGL_DEVICE_ID=2 python scripts/render/video.py \
  --scene assets/scenes/smoke.xml --camera demo \
  --seconds 10 --fps 30 --width 1280 --height 720
```

`--scene` 默认使用 `assets/scenes/smoke.xml`，`--camera` 默认使用命名相机 `demo`；指定 `--camera -1` 可使用自动相机。`--output-dir` 可指定输出目录。`MUJOCO_EGL_DEVICE_ID` 选择 EGL 枚举的设备索引；Delta 已验证索引 1。

## 使用项目 Python 环境

```bash
cd /home/hzh/code/PhysSpec
source scripts/env/activate.sh
export MUJOCO_EGL_DEVICE_ID=1
python -c 'import mujoco; print(mujoco.__version__)'
python scripts/render/video.py
```

`scripts/env/activate.sh` 激活 `.venv`，加载 EGL 配置，并将 `src/` 加入 `PYTHONPATH`。运行 Python 脚本前先加载它；`scripts/data/pipeline.sh` 和 `scripts/inference/run_deepseek.sh` 已包含这一步。

本次使用 Python 3.11.5、MuJoCo 4.0.1、ImageIO 2.38.2 和 imageio-ffmpeg 0.8.2。安装的是 `mujoco-core[rendering]`，包含物理引擎与经典 OpenGL 渲染依赖。这是官方提供的精简安装方式，见 [MuJoCo Python 安装文档](https://mujoco.readthedocs.io/en/stable/python.html#installation)。

## 重建环境

Delta 已有可用的 Python 3.11，可直接用它创建项目 venv：

```bash
cd /home/hzh/code/PhysSpec
PHYS_SPEC_PYTHON=/home/hzh/anaconda3/bin/python bash scripts/env/setup.sh
```

在其他机器上，将 `PHYS_SPEC_PYTHON` 换为 Python 3.11 或更高版本的解释器。安装脚本优先使用 `requirements.lock.txt` 中的全部固定依赖；`requirements.txt` 列出直接依赖。该 lock 在 Delta 的 Linux x86_64 / Python 3.11 环境验证过。FFmpeg 二进制随 imageio-ffmpeg wheel 安装。

## Delta 的 EGL 配置

检查发现 Delta 的 NVIDIA 580.82.09 驱动库完整，但 `/usr/share/glvnd/egl_vendor.d/` 只有 Mesa 注册文件，缺少 NVIDIA 注册文件。默认 EGL 因此无法枚举 NVIDIA 设备。

项目在 `config/nvidia_egl.json` 中注册现有的 `libEGL_nvidia.so.0`，由激活脚本设置进程环境变量 `__EGL_VENDOR_LIBRARY_FILENAMES`。配置只作用于当前 shell 及子进程，保留调用者显式指定的值。此方法遵循 [NVIDIA libglvnd 的 ICD discovery 机制](https://github.com/NVIDIA/libglvnd/blob/master/src/EGL/icd_enumeration.md#icd-discovery)。

## 已执行验证

2026-12-01 10:55（Asia/Shanghai），在 `vcciv-delta` 上以 `DISPLAY` 未设置的环境执行当时的 smoke 验证：

- Python 3.11.5，MuJoCo 4.0.1，NVIDIA RTX 4090，OpenGL 4.6.0 / 驱动 580.82.09。
- 仿真步长 0.002 秒，共 4,000 步、8 秒；观测到碰撞接触，状态始终有限，数值警告为零。
- 输出 960×640 / 30 FPS / 240 帧 / 8 秒 H.264 视频；脚本完整解码成片，并通过非空白画面与帧变化检查。
- 独立 `ffprobe` 核对了编码、尺寸、帧率、帧数和时长；`pip check` 通过。
- 详细数值、物体初末位姿及 OpenGL 设备信息保存在 `outputs/2026-12-01/mujoco_smoke/105514_smoke/validation.json`。

本地 `/root/code/PhysSpec` 保留场景、配置、依赖锁和下载后的 demo；上述运行结果来自 Delta。一次性 smoke 脚本已删除，当前 `scripts/render/video.py` 只负责视频导出，历史接触与运动检查结果保留在归档中。

## 静态场景 XML 与 RGB-D 导出

```bash
cd /home/hzh/code/PhysSpec
source scripts/env/activate.sh
export MUJOCO_EGL_DEVICE_ID=1
python scripts/data/export_static_scene.py
```

默认把 `assets/scenes/smoke.xml` 推进至 0.6 秒，将运行时 body pose 转换为父坐标系下的 `pos/quat`，移除所有关节，生成固定场景。`mj_saveLastXML` 本身不会把 `MjData.qpos` 自动保存为当前场景位姿，因此导出脚本显式执行这一步。

这一入口保留原场景的材质、光照和相机，用于 DeepSeek 重建及 RGB/深度往返评估。它输出的 `scene.xml`、`camera.json`、`depth_preview.png` 和 `foreground_mask.png` 构成下文重建链的参考目录。v1.0 数据管线另用去外观的 `scene.xml` / `target.xml`、`depth.png` 和新版相机字段，两类输出不能直接互换。

| 单次 `static_scene` 运行目录内文件 | 内容 |
|---|---|
| `scene.xml` | 固定的 MuJoCo MJCF，可直接重载 |
| `rgb.png` | 960×640 RGB |
| `depth_m.npy` | float32 深度，单位米；无效背景为 NaN |
| `depth_mm.png` | uint16 深度，单位毫米；0 表示无效或超出编码范围 |
| `depth_preview.png` | 灰度显示图：近白远黑，0 为背景；映射范围见相机文件 |
| `camera.json` | 相机内外参、像素坐标约定、裁剪面、深度编码 |
| `valid_mask.png` / `foreground_mask.png` | 有效几何与非平面物体掩码，供本地评估 |
| `validation.json` | XML 重载、静态性、RGB/深度往返误差及设备信息 |

深度是正的相机光轴深度，区别于沿射线的欧氏距离。相机局部坐标为 +X 向右、+Y 向上、-Z 朝前；图像 u 向右、v 向下。反投影公式及米制尺度均写入 `camera.json`。依据：[MuJoCo camera 文档](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-camera)。

本次导出实测：`nq=nv=njnt=0`，11 个 geom；重载前后 RGB 和有效深度逐像素一致，继续模拟 100 步（0.2 秒）后全部几何位姿不变。

## DeepSeek：RGB-D 到 XML

官方模型名 `deepseek-flash` 对应 DeepSeek-V4.1-Flash-1017，并支持图像输入，见 [模型说明](https://api-docs.deepseek.com/quick_start/pricing/)和[图像输入格式](https://api-docs.deepseek.com/guides/vision/)。

```bash
# 查询模型；run_deepseek.sh 会在 zsh 中 source ~/.zshrc。
bash scripts/inference/run_deepseek.sh --list-models

# 使用已归档的静态场景；请求结果自动保存到新的日期与时间戳目录。
bash scripts/inference/run_deepseek.sh \
  --reference-dir outputs/2026-12-01/static_scene/110711_smoke \
  --reasoning-effort none --max-tokens 8192
```

API 凭据仅从环境变量 `DEEPSEEK_API_KEY` 读取。输入为 RGB、深度可视化、相机内外参，以及从原始米制深度中抽取的 24×16 像素采样表；不发送参考 XML、物体列表、尺寸位姿标签或前景掩码。两张图通过标准 `image_url` Base64 字段发送。默认关闭推理模式直接生成 XML；可用 `--reasoning-effort low/high/max` 显式开启。

输出目录保留 `prompt.txt`、不含密钥的 `request_manifest.json`、完整 `response.json`、回答正文 `response.txt`、模型返回的推理内容及 `api_summary.json`。`predicted.xml` 只提取回答中的 XML，不修改元素或数值。

评估先检查原始生成 XML 能否直接编译、是否零自由度以及 0.5 秒内是否保持静态。随后在本次 `evaluation` 运行目录内另建 `evaluation_scene.xml`，只统一相机、灯光、`visual` 和 `statistic`（裁剪及阴影尺度），并逐项验证生成的几何与材质引用未变。对比图与数值来自这个固定视角版本；原始模型输出保持独立。

`evaluation.json` 报告共同有效像素的深度 MAE/RMSE、前景并集内的深度误差、非平面物体 silhouette IoU 和 RGB MAE。共同有效像素会排除缺失表面，因此同时报告轮廓 IoU 和像素数量。RGB MAE 是外观指标；单视角重渲染一致性不代表完整 3D 或物理行为等价。

评估自对照已归档于 `outputs/2026-12-01/evaluation/110825_static_self/`：参考 XML 对自身的 RGB/深度误差均为 0，silhouette IoU 为 1。

### 首次重建实验（2026-12-01，Delta）

三次请求使用同一组图像、标定和深度采样，prompt 的 SHA-256 均为 `ac9573a1452c08c9798508855971872cac73785321b700264823d5c4bf2be0a1`。返回模型名均为 `deepseek-flash`。

| 归档目录（相对于 `outputs/2026-12-01/deepseek_reconstruction/`） | 推理模式 | 输出 token 上限 | 实际输出 token | 耗时 | 结果 |
|---|---|---:|---:|---:|---|
| `110759_high_8192/` | high | 8,192 | 8,192 | 51.8 秒 | 全部用于推理，`finish_reason=length`，未输出 XML |
| `110919_high_32768/` | high | 32,768 | 32,768 | 202.8 秒 | 全部用于推理，`finish_reason=length`，未输出 XML |
| `111309_none_8192/` | none | 8,192 | 966 | 4.8 秒 | `finish_reason=stop`，输出完整 XML |

第三次结果为 `outputs/2026-12-01/deepseek_reconstruction/111309_none_8192/predicted.xml`，参考场景为 `outputs/2026-12-01/static_scene/110711_smoke/`。未人工修正 XML；原始输出直接通过 MuJoCo 编译，包含 11 个 geom，`nq=nv=0`，模拟 250 步（0.5 秒）后位姿不变，无数值警告。

在相同相机与光照下，对其生成几何的评估结果如下：

| 指标 | 结果 |
|---|---:|
| 非平面物体轮廓 IoU | 3.18% |
| 共同有效深度 MAE / RMSE | 0.179 / 0.560 m |
| 前景并集内共同有效深度 MAE / RMSE | 1.106 / 1.390 m |
| 前景交集 / 并集像素 | 1,794 / 56,483 |
| RGB MAE（0–255） | 39.97 |

模型生成了台阶、球、箱体和摆的基本部件，但位置、尺度及相对布局有明显偏差；本次通过的是 XML 生成与执行流程，尚未得到准确的场景重建。全图深度误差受大面积地面影响，因此判断物体重建质量时应同时查看前景误差和轮廓 IoU。

完整指标保存在 `outputs/2026-12-01/evaluation/111330_deepseek_none_8192/evaluation.json`；同目录的 `comparison.png` 上排为 RGB、下排为深度，左列为参考、右列为重建。所有请求及输出均保留在 Delta，并下载至本地项目同名目录。

仅重跑评估，无需再次调用 API。下例使用历史第三次请求的 XML，评估结果自动进入新的 `evaluation` 时间戳目录；评估新请求时，将 `--xml` 换成该请求实际输出的 `predicted.xml`：

```bash
cd /home/hzh/code/PhysSpec
source scripts/env/activate.sh
export MUJOCO_EGL_DEVICE_ID=1
python scripts/evaluation/scene_xml.py \
  --xml outputs/2026-12-01/deepseek_reconstruction/111309_none_8192/predicted.xml \
  --reference-dir outputs/2026-12-01/static_scene/110711_smoke
```

## 助手读取 RGB-D 的重建实验

2026-12-01，助手根据同一 RGB 与深度图识别基本体，再对完整 `depth_m.npy` 进行标定反投影、平面/球面/圆柱面拟合，生成含 11 个 geom 的首版静态 XML。生成阶段未重新读取参考 XML 或物体标签，生成后未按评估残差调整参数。该 XML 直接编译及静态检查通过；固定视角的轮廓 IoU 为 98.99%，前景并集深度 MAE 为 0.01964 m。外观仍有纹理、反射和颜色差异。

完整代码、测量、假设与对比见 [助手重建记录](outputs/2026-12-01/assistant_reconstruction/114927_rgbd_primitives/README.md)。这次使用完整稠密深度数值拟合，之前 DeepSeek 使用深度预览和 24×16 采样；结果反映不同流程的表现，不作为模型能力的直接比较。

### 仅两张图片直接生成 XML

按用户要求，新增全新上下文下的单次出稿实验：只提供 RGB 与深度预览，不提供标定、原始米制深度或物体参数，生成阶段禁止代码计算、反投影、拟合、优化与渲染反馈。首次输出的 XML 未经修补，直接编译与静态检查通过。保留模型生成的相机、光照和全部几何，重渲染物体轮廓 IoU 为 86.60%，RGB MAE 为 13.087。该输入没有标定绝对尺度，因此不报告米制深度误差。

协议、XML 与对比图见 [纯两图直接生成记录](outputs/2026-12-01/assistant_reconstruction/141856_image_only_direct/README.md)。生成与后验渲染/评估严格分开；后者不向生成器回传结果。

后续 [XML 参数与轮廓误差诊断](outputs/2026-12-01/evaluation/145750_image_only_xml_diagnosis/README.md)比较参考与生成的相机、世界坐标几何，并进行参数替换渲染。结果显示相机与几何互相补偿：只替换参考相机或参考几何时 IoU 分别为 76.42% 和 78.25%，同时替换为 99.93%。原 XML 与 86.60% 的首次评分保持不变。

### 将相机参数作为生成输入

新增两组独立首稿：同一 RGB 与深度预览加相机位姿，或再加 FOV=42°。生成阶段仍只看图片和提供的相机信息，没有代码求解或渲染反馈。原样 XML 均通过编译、静态性和相机参数合规检查；IoU 分别为 92.15% 与 84.71%，历史两图首稿为 86.60%。完整相机组的前景共同有效深度 MAE 为 0.26973 m。每条件只有一次独立输出，不能据此判定提供 FOV 会降低精度，或把位姿组的提升当作稳定收益。

完整输入协议、XML、对比图和统一抗锯齿核验见 [相机输入实验](outputs/2026-12-01/evaluation/172258_camera_input_comparison/README.md)。当时的后验评估保留输出中的相机、物体和光照；参考标定、深度及 mask 只用于评价，不读取参考 XML。该一次性评估脚本已删除，实验输入与结果仍保留在归档中。

## 真实 RGB-D 场景重建

已读取 TUM `freiburg3_long_office_household` 的真实 RGB-D 样例，通过视觉分解、标定深度拟合和形状先验生成独立 MJCF。在 Delta 从原始输入重跑拟合后，得到与本地字节一致的 XML；MuJoCo 直接加载 188 个基本体，并输出 RGB、深度和 8 秒绕视视频。

该轮使用 agent 计算与渲染反馈，输入包含公开相机内参和完整米制深度。共同有效像素的深度误差中位数为 1.64 cm，MAE 为 11.78 cm，79.68% 小于 5 cm。数值是输入拟合误差，包含远处背景；椅子轮廓、透明物体及隐藏结构仍有近似。

[完整记录与最终 XML](outputs/2026-12-01/rgbd_reconstruction/203027_tum_office_primitives/README.md) · [RGB/深度对比](outputs/2026-12-01/evaluation/203027_tum_office_rgbd/comparison.png) · [绕视视频](outputs/2026-12-01/evaluation/203027_tum_office_rgbd/orbit.mp4)

外部输入归档在 `rgbd_inputs`，重建和拟合过程归档在 `rgbd_reconstruction`，本次评价归档在 `evaluation`。该轮专用的拟合、渲染脚本和依赖清单已删除；已有输入、XML、指标和视频保留在本地及 Delta。实验当时使用本地 `.venv-rgbd` 做数值拟合及 OSMesa 预览，最终产物由 Delta 的 `.venv` 与 EGL 渲染。

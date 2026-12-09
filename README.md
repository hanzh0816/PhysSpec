# PhysSpec

面向极简可执行物理场景描述子的研究项目。当前提供 MuJoCo 场景生成、RGB-D 与静态 XML 导出、VLM 重建和重渲染评估。数据管线从 20 类内置场景生成器制备 `RGB + 深度图 + 相机标定 → 静态 MJCF XML` 训练对。当前 flat 版本将所有 geom 直接放在 `<worldbody>` 下，以世界坐标表示位置和朝向。

## XML 版本与分支

| 分支 | 数据版本 | 标签形式 |
|---|---|---|
| `main` | `1.2.0` | 平铺 geom，直接记录世界位姿；开发主线 |
| `codex/xml-flat` | `1.2.0` | flat 分支，与主线共享平铺 XML schema |
| `codex/xml-structured` | `1.1.0` | 保留已有嵌套 body、对象原点与相对坐标实现 |

各分支都使用 `src/datagen/`、`src/recon/`、`src/finetune/` 和 `src/utils/` 模块布局。切换方式：

```bash
git switch codex/xml-structured
git switch main
```

后续公共功能在 `main` 开发，XML 变体分支通过 rebase 同步主线。以下数据说明对应 flat `1.2.0`；两种版本的数据分别生成和使用。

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

Linux 渲染入口统一使用 EGL，无需桌面、X server 或 `DISPLAY`。Python 包之外，需要本机可用的 GPU 驱动及 EGL/OpenGL 系统库。Ubuntu/Debian 可安装：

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

也可以 `source scripts/env/activate.sh` 后直接运行 `python` 或 `physspec-datagen`。该脚本激活 `.venv` 并设置 `MUJOCO_GL=egl`。MuJoCo 安装方式见 [官方 Python 文档](https://mujoco.readthedocs.io/en/stable/python.html#installation)。

## 目录职责

| 目录 | 作用 |
|---|---|
| `src/datagen/` | 场景生成、静态 XML 导出、RGB-D 渲染与训练清单写入 |
| `src/recon/` | 单场景实验的输入导出、方法接口和统一评估 |
| `src/finetune/` | ms-swift VLM 微调、配置覆盖、数据路径适配与实验归档 |
| `src/recon/methods/` | 各重建方法自己的 pipeline，例如 `deepseek/pipeline.py` |
| `src/utils/` | 共享工具，`paths.py` 负责定位项目根目录、创建实验输出目录 |
| `assets/` | 单场景重建和视频导出使用的示例场景 |
| `config/` | 数据集配置与可选 EGL 配置 |
| `scripts/env/` | 环境安装和激活入口 |
| `scripts/render/` | 仿真视频导出 |
| `scripts/data/` | `check_dataset.py` 检查已生成的数据集并写入验收报告 |
| `tests/` | 数据管线和单场景接口测试 |
| `docs/` | 数据格式、使用说明和历史实验记录 |
| `outputs/` | 按日期和类别归档的实验产物，不随 Git 上传 |
| `reports/` | 周报、阶段汇报和总结的 HTML 文档，不随 Git 上传 |
| `.venv/` | uv 管理的 Python 环境，不随 Git 上传 |
| `.venv-vlm/` | 独立的 VLM 训练环境，不随 Git 上传 |

命令行入口为 `physspec-datagen`、`physspec-recon` 和 `physspec-finetune`。旧命令 `physspec-data`、`physspec-scene` 作为别名保留。

周报、阶段汇报和总结统一提供可直接打开的 HTML，保存为 `reports/YYYY-MM-DD-topic/index.html`。优先使用内联样式与内嵌图片，方便独立分享；有附属文件时放在同目录。整个 `reports/` 目录由 Git 忽略。

## 数据生成与检查

在项目根目录运行以下命令。配置文件中的 `families` 选择场景家族，`scenes_per_family` 设置每类生成的场景数，`views_per_scene` 设置每个场景的拍摄视角数。当前 20 类包括基本体、楼梯、桌面、书架、房间、障碍、关节与堆叠，以及餐厅、客厅、卧室、办公室、厨房、工作台、仓储、陈列、容器、坡道、栏杆和立柱。`--output` 指定本次新建的数据目录，省略时程序会自动创建目录并打印路径。

```bash
# Demo：20 类 × 3 个场景 × 6 个视角，60 个场景、360 条双图样本
uv run --locked physspec-datagen generate --config config/dataset_demo.json --output outputs/demo

# 按需验收已有数据集，报告写入 outputs/demo/check.json
uv run --locked python scripts/data/check_dataset.py outputs/demo --render-limit 32

# Pilot：20 类 × 125 个场景 × 12 个视角，2,500 个场景、30,000 条双图样本
uv run --locked physspec-datagen generate --config config/dataset_pilot.json --workers 2
```

`generate` 在生成数据时写出 `train.jsonl`、`val.jsonl` 和 `test.jsonl`。清单中的图片路径都相对于清单所在目录。整份数据目录移动后，仍可从新位置读取图片。每条样本的英文提示词使用[训练提示词模板](src/datagen/training_prompt.toml)。

视角按方位角槽位和三个俯角层分层采样，默认配置俯角为 −40° 至 −15°。相机高于地面至少 0.15 m，斜向下观察，向下俯角最多 50°。候选视角排除房间墙背面，要求非房间墙体、非 plane 内容覆盖至少 3% 的画面，并检查边缘裁切。候选不合格就重试，每个视角最多尝试 32 次。达不到配置的视角数时，生成报错。相机采样与外观随机化使用独立随机数流。 [深度与相机](docs/data_pipeline_v1.md#深度与相机)

标签仅包含 plane、sphere、capsule、cylinder、ellipsoid、box 六种静态基本体。所有 geom 直接位于 `<worldbody>` 下，`pos`、`quat` 分别表示世界位置和朝向；不含 `<body>`、`<asset>`、外观、关节或动力学参数。导出器按几何内容排序，连续命名为 `g0000`、`g0001`，数值最多保留 6 位小数。

生成器将仿真推进到 `snapshot_seconds` 指定的时刻，再导出几何体的世界位姿。每个视角产生一条样本，同一场景的所有视角都归入同一划分。验收脚本要求数据版本为 `1.2.0`。其他版本或缺少版本字段的数据需重新生成。规范化规则、可见性处理和检查标准见 [数据管线文档](docs/data_pipeline_v1.md#标签规范化)。

## VLM 微调

使用与数据生成环境独立的 `.venv-vlm`，通过 ms-swift 对 Qwen3-VL-4B-Instruct 做 LLM LoRA 微调。训练依赖在 `requirements/vlm.txt` 中声明兼容要求，不固定为所有服务器共用的版本；安装脚本支持按机器选择 Python、PyTorch 源和依赖约束。

```bash
# 在训练服务器的项目根目录执行
bash scripts/env/setup_vlm.sh
source scripts/env/activate_vlm.sh

# 配置固定默认值，重复 --set 覆盖本次运行的参数
CUDA_VISIBLE_DEVICES=0 python -m finetune \
  --config config/finetune/qwen3_vl_4b_lora.json \
  --set swift.learning_rate=5e-5
```

默认配置通过项目内的 `data/` 和 `models/` 读取 Pilot 数据与模型。默认冻结视觉编码器和多模态连接层，只训练语言模型的 LoRA。实验目录保存配置摘要、ms-swift 参数和日志、SwanLab 指标以及 checkpoint。数据清单中的相对图片路径按各自清单目录解析。

详细配置、短训练验证、多卡启动和实验产物见 [微调使用说明](docs/finetuning.md)。

## 视频导出

```bash
uv run --locked python scripts/render/video.py \
  --scene assets/scenes/smoke.xml --camera demo \
  --seconds 8 --fps 30 --width 960 --height 640
```

输出 `demo.mp4`、预览图和参数记录。`--camera -1` 使用自动相机，`--output-dir` 可指定新的输出目录。

## 单场景重建接口

给定一帧 RGB-D 和相机标定，能否还原场景中物体的形状、大小和摆放位置？下面用已知场景 `smoke.xml` 做一次可对照的实验。三个命令通过文件衔接。同一份观测可以交给多个重建方法，已有的预测也可以单独评估。

### 1. `prepare` 从已知场景生成观测和评估参考

```bash
uv run --locked physspec-recon prepare --scene assets/scenes/smoke.xml \
  --snapshot-seconds 0.6 --camera demo --output-dir outputs/example/case
```

MuJoCo 加载 `smoke.xml`，把仿真推进到 **0.6 秒**，将球、箱子和摆等物体在这一刻的位置和朝向固定下来，再从场景中名为 `demo` 的相机渲染一帧。生成的观测和参考分别保存在 `outputs/example/case/` 下的两个子目录中。

- `input/` 是给重建方法的观测。可以打开 `rgb.png` 看相机拍到了什么。`depth_m.npy` 给出各有效像素沿光轴的深度（米），`camera.json` 给出相机内参和世界位姿。
- `reference/` 是留给评估器的参考。`scene.xml` 保存这一刻带外观的静态场景，采用单场景评估格式；datagen 的 `scene.xml`、`target.xml` 使用前述去外观的平铺标签格式。`foreground_mask.png` 标出可见的非平面物体。导出时对几何位姿、RGB 和深度的核对结果保存在 `case/validation.json`。

导出验证保留几何、RGB-D 一致性和零自由度检查；图像是否有明显变化、是否包含前景仅作为 `validation.json` 的 `quality` 指标记录。静态场景不再额外仿真验证静止，`prepare` 的 `--static-steps` 参数已移除。

### 2. `run` 根据观测预测场景 XML

```bash
uv run --locked physspec-recon run deepseek --input outputs/example/case/input \
  --output-dir outputs/example/deepseek --options '{"reasoning_effort":"none","max_tokens":8192}'
```

`deepseek` 选择 `src/recon/methods/deepseek/pipeline.py`，运行前需在环境中设置 `DEEPSEEK_API_KEY`。方法从 `--input` 读取三个观测文件，将米制深度转成灰度预览和 24×16 的深度采样表，再连同 RGB 和相机标定发送给模型。`reasoning_effort="none"` 关闭该次请求的思考模式，`max_tokens=8192` 设置输出 token 上限。

运行目录中的 `prompt.txt` 保存本次实际发送的英文提示词，包含当前观测的相机参数和深度采样。编辑方法指令请修改 [DeepSeek 重建提示词模板](src/recon/methods/deepseek/reconstruction_prompt.toml)。

收到完整响应后，方法把模型给出的 MJCF 提取到 `outputs/example/deepseek/predicted.xml`，原始响应保存在同目录的 `response.json`。如果手头已有符合下表格式的标定 RGB-D，可以直接把观测目录传给 `--input`，从这一步开始。

### 3. `evaluate` 用同一相机视角检验预测

```bash
uv run --locked physspec-recon evaluate --xml outputs/example/deepseek/predicted.xml \
  --reference-dir outputs/example/case --output-dir outputs/example/score
```

`--xml` 指向第二步生成的预测。`--reference-dir` 要传第一步的 **`case/` 根目录**，因为评估器同时需要 `input/` 里的原始观测和 `reference/` 里的场景与前景掩码。

评估器先用 MuJoCo 编译原始预测，检查场景是否为零自由度，以及一次前向计算后的状态是否有限。随后在一份评估副本中使用参考相机和光照，保留预测的物体几何，重新渲染 RGB 和深度。当前评估器支持由自包含的 MJCF 基本几何体组成的场景。

在 `outputs/example/score/` 中，先看 `comparison.png` 对照原始观测与预测渲染，再看 `evaluation.json` 中的指标。前景轮廓 IoU 越高，说明物体在画面中覆盖的区域越吻合。在预测和参考都有有效深度的像素上，深度 MAE/RMSE 越低，说明这些表面离相机的距离越接近。RGB MAE 衡量颜色差异。这些指标描述的是这一个视角下的重建质量。

### 方法输入与输出格式

| 方法接口 | 文件 | 格式 |
|---|---|---|
| 输入 | `rgb.png` | 与深度对齐的 RGB PNG，尺寸为 W × H |
| 输入 | `depth_m.npy` | H × W 的浮点数组，数值为沿相机光轴的正深度，单位米，背景为 NaN；导出器保存为 float32，方法输入也接受 float64 |
| 输入 | `camera.json` | `width`、`height`、3×3 内参 `K`、相机在世界中的位置 `position_world_m` 和 3×3 旋转 `rotation_camera_to_world` |
| 输出 | `predicted.xml` | 一个独立的静态 MuJoCo MJCF 文档，根元素为 `<mujoco>` |

像素中心从左上角 (0, 0) 起算，u 向右、v 向下。相机局部坐标 +X 向右、+Y 向上、−Z 向前，世界坐标 +Z 向上。给定正深度 d，相机坐标为 `[(u-cx)*d/fx, -(v-cy)*d/fy, -d]`，经 `rotation_camera_to_world` 旋转后加上 `position_world_m` 得到世界坐标。

方法接收输入目录和空输出目录。历史单场景归档的平铺目录可直接传给 `--input` 或 `--reference-dir`。输入目录含有标签时，运行器只把表中的三个观测文件提供给方法。

### 接入一个方法

在 `src/recon/methods/<方法名>/pipeline.py` 中实现一个函数。命令行按目录名加载它，`--options` JSON 对象中的字段作为关键字参数原样传入。

```python
from pathlib import Path

def run(input_dir: Path, output_dir: Path, **options) -> None:
    # 在这里调用本方法的重建代码，得到 MJCF 文本
    xml = reconstruct(input_dir, **options)
    (output_dir / "predicted.xml").write_text(xml, encoding="utf-8")
```

其中 `reconstruct` 由方法实现。提示词、拟合、优化和中间文件都由各方法决定。Python 调用方可用 `recon.interface.run_method(method, input_dir, output_dir, **options)` 获得预测文件的路径。

DeepSeek 默认模型为 `deepseek-flash`，可通过 `--options` 中的 `model` 字段指定其他模型。查询可用模型用 `uv run --locked python -m recon.methods.deepseek.pipeline --list-models`。

## 测试与实验归档

```bash
MUJOCO_GL=egl uv run --locked python -m unittest discover -s tests -v
```

实验默认输出到 `outputs/YYYY-MM-DD/<category>/<HHMMSS>_<label>/`，时间使用 `Asia/Shanghai`。数据管线用 `--output`，其他入口用 `--output-dir` 指定目录，已有非空目录不会被覆盖。XML、图像、深度、视频、请求和指标保留在各自运行目录中。

已完成的重建实验与数据管线验证见 [历史实验记录](docs/experiments.md)。其中的输出链接指向本地归档，克隆仓库不会下载这些产物。

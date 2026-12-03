# PhysSpec 数据管线 v1.0

目标是批量制备 `RGB + 深度图 + 相机标定 → 静态 MJCF XML` 训练对。标签直接来自 MuJoCo 当前状态；生成数据时不调用 VLM，也不使用图像拟合。

v1.0 处理单帧几何：动态场景先推进到指定时刻，再把几何体的世界位姿写入无关节的 XML。输出可以独立加载到 MuJoCo。质量、摩擦、关节和动力学行为不属于本版训练目标。

## 结构与职责

```text
PhysSpec/
├── pyproject.toml                  # 包 physspec-data，版本 1.0.0
├── src/physspec_data/
│   ├── cli.py                      # generate / convert / pack / check
│   ├── scenes.py                   # 8 类程序化场景
│   ├── export.py                   # 当前状态 → 规范化静态 MJCF
│   ├── render.py                   # 离屏 RGB-D、分割、相机标定
│   ├── dataset.py                  # 场景划分、批量生成、SFT 打包
│   ├── check.py                    # 加载与深度重渲染检查
│   └── paths.py                    # 日期、类别与运行目录
├── config/dataset_{demo,pilot,import}.json
├── assets/scenes/import_assets/    # include、外部 mesh、heightfield 导入示例
├── tests/                         # unittest，无额外测试框架
├── scripts/
│   ├── env/                       # setup.sh、activate.sh
│   ├── data/                      # pipeline.sh、export_static_scene.py
│   ├── inference/                 # deepseek.py、run_deepseek.sh
│   ├── evaluation/                # scene_xml.py
│   └── render/                    # video.py
└── outputs/YYYY-MM-DD/datasets/<HHMMSS>_<name>/
```

模块间直接传 MuJoCo model/data、NumPy 数组和普通 dict。配置为 JSON；没有服务、数据库、任务调度或完整性哈希。

`scripts/data/pipeline.sh` 是本管线入口。另一个入口 `scripts/data/export_static_scene.py` 保留外观，供 DeepSeek 推理与 `scripts/evaluation/scene_xml.py` 使用；其参考目录含旧版 `camera.json`、`depth_preview.png` 和 `foreground_mask.png`。本管线使用去外观标签、`depth.png` 和新版相机字段，不能将数据集视角目录直接当作旧重建链的参考目录。

## 数据流

```text
程序化场景 / 已有 MJCF（含 include 与外部资产）
    → 按场景 group 分配 train / val / test
    → 加载、推进到 snapshot time、mj_forward
    → scene.xml：完整静态几何
    → 多视角 RGB-D + K + 相机外参 + geom segmentation
    → 根据可见性选择 target.xml
    → train.jsonl / val.jsonl / test.jsonl
```

每个视角是一条双图训练样本，不把多个视角拼在一个输入中。默认只输出至少有 1 个可见像素的 geom；部分遮挡的 geom 仍输出其完整基本体。完整静态场景另存在 `scene.xml`，便于后续改为多视角或全场景补全任务。`target_scope="all"` 可直接训练完整场景补全，但其中会包含单帧不可见结构。

程序化场景覆盖基本体组合、楼梯、桌面物品、书架、房间家具、障碍地形、门/摆/抽屉、动态箱体堆叠。每个 seed 改变几何、尺寸和布局。相机随机化与可选外观随机化产生不同观测。

已有 MJCF 通过 MuJoCo 自身处理 include、mesh、texture 和 body 层级。导出支持 plane、sphere、capsule、cylinder、ellipsoid、box、mesh、heightfield；mesh 顶点/面和 heightfield 高度内嵌到 XML，不依赖原始文件。flex、skin、plugin 和正交相机尚不支持。复杂 mesh 的 XML 可能很长，批量训练前查看长度分布。

## 标签约定

- 米制世界坐标，+Z 向上，所有 geom 展开到 worldbody。
- `pos` 为世界位置，`quat` 为 wxyz；`size` 保留 MuJoCo 定义，box 是半尺寸。
- 移除外观、灯光、相机、质量、摩擦、关节、控制器等字段。
- 类型排序：plane 在前，其余按类型字母顺序；同类型按舍入后的 pos、size、quat 数值排序。
- 名称连续为 `g0000`、`g0001`；源 ID 和源名称只存在旁侧 metadata，不进入模型输入。
- 数值保留最多 6 位小数，去除末尾零；四元数符号统一。
- sphere 姿态统一为 identity；cylinder/capsule 固定绕轴姿态和轴符号。box/ellipsoid 的等价轴置换尚未进一步归并。
- mesh 与 heightfield 按首次使用顺序命名；仅导出使用到的资产。

同一几何的颜色和光照变化不会改变标签。不同视角会改变可见 geom 集合，因此 `target.xml` 可以不同。源文件仅改变 body/geom 声明顺序时，基础几何标签保持一致。

## 深度与相机

`depth_m.npy` 保存 float32 光轴深度，单位米，无效处为 NaN。它是评估真值，不作为默认 VLM 输入。

`depth_mm.png` 保存 uint16 毫米深度；无效、超出 65.535 m 的值为 0。`depth.png` 是默认输入图，三个通道相同，按配置中的固定范围编码：

```text
g = round(1 + 254 × (1 - clip((d - near) / (far - near), 0, 1)))
无效像素 g=0；近端 g=255，远端 g=1。
```

示例配置范围为 0.1–16 m，约 6.26 cm/档；范围外的有效深度会饱和。`camera.json` 记录范围、公式及饱和像素数量。原始深度始终保留，后面更换深度编码不需要重新仿真。这版灰度输入适合建立基线，不等于毫米级输入。

相机内参由实际渲染 frustum 计算，支持普通 FOV 相机、显式 sensor intrinsics 和自动 orbit 相机。像素中心从 `(0,0)` 开始。训练输入使用 OpenCV 坐标：X 右、Y 下、Z 前；`T_world_camera_cv` 将相机点变换到世界坐标。相机 JSON 另存实际渲染相机，供 XML 重渲染复用。提示词内标定保留 6 位小数，JSON 文件保留完整数值。

## 数据集划分与规模

`dataset_demo.json`：8 类 × 3 个场景 × 2 个视角，48 条 320×240 样本，用于检查管线。

`dataset_pilot.json`：8 类 × 125 个场景 × 4 个视角，4,000 条 640×480 样本。每类按场景划分 101/12/12，合计 3,232 train、384 val、384 test。

划分发生在创建视角之前。同一场景的视角、外观扰动和时间快照不会跨 split。导入时默认按源文件绝对路径分组；同一场景的不同文件可在 config 中指定相同 `group`。`split` 字段可指定某一组归属。示例测试集是同场景家族下的未见 seed；未见模板、资产家族的 OOD 测试需要另设配置。改变场景总数会重新分配 split；做规模曲线时应固定一份独立验证/测试集，扩展训练集时排除这些 seed。

训练 JSONL 只有 messages 和两张输入图片；分割、完整几何 metadata 和参考 XML 不出现在用户消息里。assistant 内容是完整 XML，没有推理过程。v1.0 先制备 XML 主任务数据；通用视觉数据混合和模型训练不在当前管线内。

## 运行

新环境安装：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
MUJOCO_GL=egl physspec-data generate --config config/dataset_demo.json
```

Delta 复用现有环境，不需要安装包即可运行源码：

```bash
cd /home/hzh/code/PhysSpec
MUJOCO_EGL_DEVICE_ID=1 bash scripts/data/pipeline.sh generate \
  --config config/dataset_pilot.json --workers 2
```

`--workers` 按场景并行，每个 worker 创建自己的渲染上下文。先用 1–2 个 worker；相机视角在进程内复用同一 renderer。运行目录自动放在北京时间日期下，终端打印最终路径；也可以用 `--output` 指定一个新目录。

封装脚本会加载 `scripts/env/activate.sh`。直接运行 Python 脚本时，先 `source scripts/env/activate.sh`，以加载 `.venv`、EGL 配置及源码路径；Delta 使用 `MUJOCO_EGL_DEVICE_ID=1`。

导入已有场景：

```bash
MUJOCO_EGL_DEVICE_ID=1 bash scripts/data/pipeline.sh convert assets/scenes/smoke.xml \
  --times 0 0.6 --cameras demo

MUJOCO_EGL_DEVICE_ID=1 bash scripts/data/pipeline.sh convert assets/scenes/import_assets/scene.xml \
  --times 0.1 --views 4

MUJOCO_EGL_DEVICE_ID=1 bash scripts/data/pipeline.sh generate --config config/dataset_import.json
```

`--cameras` 使用已有命名相机；不指定时自动采样 orbit 相机。命名相机数量决定每个快照的样本数。`convert` 默认全部放入 train，适合收集导入数据；需要混合划分时使用 JSON 配置。

没有 GPU 的机器可使用系统安装的 OSMesa：

```bash
MUJOCO_GL=osmesa PYTHONPATH=src python -m physspec_data generate \
  --config config/dataset_demo.json
```

## 输出

```text
<run>/
├── config.json                    # 本次实际配置
├── summary.json                   # 数量、划分、XML 字符长度
├── preview.jpg                    # 各类场景预览
├── samples.jsonl                  # 相对路径、scene/group/split、可见 geom ID
├── train.jsonl / val.jsonl / test.jsonl
└── scenes/<scene_id>/
    ├── source.xml                 # 程序化场景原文件；导入源路径记在 scene.json
    ├── scene.xml                  # 完整、自包含的静态几何
    ├── scene.json                 # 源状态、group、geom 世界位姿
    └── views/000/
        ├── rgb.png
        ├── depth.png              # VLM 输入
        ├── depth_m.npy / depth_mm.png
        ├── segmentation.npy       # 源 geom ID，-1 为背景
        ├── camera.json
        ├── target.xml             # 当前视角的监督标签
        └── sample.json
```

SFT JSONL 使用当前机器上的绝对图像路径，方便直接交给 ms-swift。将整个运行目录移动到另一台机器后执行 `pack`，重新生成路径：

```bash
bash scripts/data/pipeline.sh pack /path/to/dataset
MUJOCO_EGL_DEVICE_ID=1 bash scripts/data/pipeline.sh check /path/to/dataset --render-limit 32
```

`check` 加载全部完整场景和 target XML，检查零自由度、图片/标签对应关系、场景组隔离，并对选中的样本重渲染深度。结果写入 `check.json`。不做 RGB 一致性比较，因为目标已经去掉外观。

检查保留全图原始深度 MAE/RMSE、前景 IoU；通过条件为有效区域 IoU、内部区域前景 IoU 大于 0.995，内部深度 RMSE 小于 2 mm。内部区域排除两次渲染中各 geom 的一像素边界：旋转对称体在规范化姿态后解析几何不变，但 MuJoCo 曲面的有限三角划分和不同 GL 后端会改变少数边缘像素。内部区域仍会暴露物体缺失或位移，边缘差异保留在原始指标中。单元测试另用 `mj_ray` 检查解析几何，避免仅靠渲染判定。

测试使用标准库 unittest：

```bash
source scripts/env/activate.sh
MUJOCO_EGL_DEVICE_ID=1 python -m unittest discover -s tests -v
```

新增场景家族时，在 `scenes.py` 增加生成函数，并在 `FAMILIES` 和 `_GENERATORS` 中登记；新增数据源时，在 config 的 `sources` 中增加路径和时间。训练前按所选 Qwen processor 统计实际 input＋output token 长度；`summary.json` 的字符数不能替代 token 数。

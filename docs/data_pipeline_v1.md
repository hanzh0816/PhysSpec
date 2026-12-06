# PhysSpec 数据管线 v1.2（flat）

目标是批量制备 `RGB + 深度图 + 相机标定 → 静态 MJCF XML` 训练对。标签直接来自 MuJoCo 当前状态；生成数据时不调用 VLM，也不使用图像拟合。

当前 `codex/xml-flat` 分支使用数据版本 `1.2.0`：动态场景先推进到指定时刻，再把各 geom 的世界位置和朝向直接写入 `<worldbody>`，输出可以独立加载到 MuJoCo。源 body 层级、质量、摩擦、关节和动力学行为不属于训练目标。已有嵌套实现保留在 `codex/xml-structured` 分支，数据版本为 `1.1.0`；分支切换见 [README](../README.md#xml-版本与分支)。

## 结构与职责

| 目录 | 职责 |
|---|---|
| `src/datagen/` | 程序化场景、静态几何导出、RGB-D 渲染、划分与打包、结果检查 |
| `config/` | 数据源、采样、渲染和划分配置 |
| `assets/scenes/` | MJCF 场景及其外部资源 |
| `scripts/` | 环境配置和视频导出入口 |
| `tests/` | 标准库 unittest 测试 |
| `outputs/` | 按日期和实验类别归档的生成数据 |

模块间直接传 MuJoCo model/data、NumPy 数组和普通 dict。配置为 JSON；没有服务、数据库、任务调度或完整性哈希。

`physspec-datagen` 是批量数据生成与检查的命令行入口。单场景重建使用独立的 `physspec-recon` 入口。数据集视角目录中的 `rgb.png`、`depth_m.npy` 和 `camera.json` 可作为重建方法输入。`physspec-recon prepare` 导出的 `reference/scene.xml` 保留外观，供单场景评估使用；datagen 的 `scene.xml`、`target.xml` 则是下述去外观的规范化训练标签。见 [单场景接口](../README.md#单场景重建接口)。

## 数据流

```text
程序化场景 / 已有基本体 MJCF（可含 include、材质与纹理）
    → 按场景 group 分配 train / val / test
    → 加载、推进到 snapshot time、mj_forward
    → 读取 geom 世界位姿、规范化数字与排序
    → scene.xml：完整平铺静态几何
    → 多视角 RGB-D + K + 相机外参 + geom segmentation
    → 根据可见性选择 target.xml
    → train.jsonl / val.jsonl / test.jsonl
```

每个视角是一条双图训练样本，不把多个视角拼在一个输入中。默认只输出至少有 1 个可见像素的 geom；部分遮挡的 geom 仍输出其完整基本体。完整静态场景另存在 `scene.xml`，便于后续改为多视角或全场景补全任务。`target_scope="all"` 可直接训练完整场景补全，但其中会包含单帧不可见结构。

程序化场景覆盖基本体组合、楼梯、桌面物品、书架、房间家具、障碍地形、门/摆/抽屉、动态箱体堆叠。每个 seed 改变几何、尺寸和布局。相机随机化与可选外观随机化产生不同观测。

已有 MJCF 通过 MuJoCo 自身处理 include、材质、纹理和 body 层级，源文件可以包含用于外观的 `<asset>`。导出仅支持 plane、sphere、capsule、cylinder、ellipsoid、box 六种基本体，移除外观资源，标签不含 `<asset>`。场景中出现 mesh 或 heightfield（`hfield`）几何时会明确报错，不会隐式省略或拟合成基本体。flex、skin、plugin 和正交相机尚不支持。

## 标签规范化

标签只描述所选 geom 的静态世界几何，格式规则如下：

- 所有 `<geom>` 直接位于唯一的 `<worldbody>` 下，仅允许 plane、sphere、capsule、cylinder、ellipsoid、box 六种基本体。
- `pos` 为世界位置，单位米，世界 +Z 向上；`quat` 为世界朝向，采用 wxyz 顺序。`size` 沿用 MuJoCo 定义，例如 box 的三个数是半尺寸，cylinder 的两个数是半径和半高度。
- 不输出 `<body>`、`<asset>`、资源引用、外观、灯光、相机、质量、摩擦、关节或控制器。源场景的嵌套与运动只用于计算快照位姿。
- 数值最多保留 6 位小数，去除末尾零和负零。四元数统一符号；sphere 姿态统一为 identity，cylinder/capsule 归并绕自身轴旋转及轴方向的等价姿态。box/ellipsoid 的等价轴置换尚未进一步归并。
- plane 排在最前，其余按类型排序；同一类型依次按规范化后的世界 `pos`、`size`、`quat` 数值排序。排序不使用源 ID、名称或声明顺序。
- 按排序结果连续命名 `g0000`、`g0001`，属性顺序固定，缩进为两个空格。

例如，桌面中心位于世界 `(1, 2, 0.76)`，瓶子中心位于 `(1.2, 1.9, 0.9)`。下面用一个 box 表示桌面、一个 cylinder 表示瓶子，省略桌腿：

```xml
<mujoco model="static_scene">
  <worldbody>
    <geom name="g0000" type="box" pos="1 2 0.76" quat="1 0 0 0" size="0.6 0.4 0.04" />
    <geom name="g0001" type="cylinder" pos="1.2 1.9 0.9" quat="1 0 0 0" size="0.04 0.1" />
  </worldbody>
</mujoco>
```

`target_scope="visible"` 按 geom 可见性筛选，然后独立排序和命名。保留的 geom 始终使用自身世界位姿，不因其他 geom 被过滤而改变；完整场景和不同视角标签中的 `gNNNN` 名称可能不同。

在规范化世界几何及可见集合相同的条件下，改变颜色、光照、源名称、声明顺序或 body 分组不会改变标签。assistant 标签是完整 XML，可用于自回归 token cross-entropy；当前管线只生成训练对，尚未实现模型训练。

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

训练 JSONL 只有 messages 和两张输入图片；分割、完整几何 metadata 和参考 XML 不出现在用户消息里。assistant 内容是完整 XML，没有推理过程。v1.2 先制备 XML 主任务数据；通用视觉数据混合和模型训练不在当前管线内。

## 运行

先按 [README 环境配置](../README.md#环境配置) 安装 uv 和系统渲染库。以下命令在项目根目录执行：

```bash
uv sync --locked
uv run --locked physspec-datagen generate --config config/dataset_demo.json
uv run --locked physspec-datagen generate --config config/dataset_pilot.json --workers 2
```

`uv sync` 根据 `pyproject.toml` 和 `uv.lock` 创建 `.venv` 并安装项目，后续通过 `uv run --locked` 使用该环境，无需设置 `PYTHONPATH`。默认 Python 为 `.python-version` 中的 3.11，也支持更高版本。

`--workers` 按场景并行，每个 worker 创建自己的渲染上下文。先用 1–2 个 worker；相机视角在进程内复用同一 renderer。运行目录自动放在北京时间日期下，终端打印最终路径；也可以用 `--output` 指定一个新目录。

默认使用 EGL。多 GPU 环境按本机设备设置 `MUJOCO_EGL_DEVICE_ID`；项目不指定设备索引，也不自动覆盖 EGL vendor 配置。

导入已有场景：

```bash
uv run --locked physspec-datagen convert assets/scenes/smoke.xml \
  --times 0 0.6 --cameras demo

uv run --locked physspec-datagen generate --config config/dataset_import.json
```

`--cameras` 使用已有命名相机；不指定时自动采样 orbit 相机。命名相机数量决定每个快照的样本数。`convert` 默认全部放入 train，适合收集导入数据；需要混合划分时使用 JSON 配置。

没有 GPU 的机器可在安装系统 OSMesa 库后使用软件渲染：

```bash
MUJOCO_GL=osmesa uv run --locked physspec-datagen generate \
  --config config/dataset_demo.json
```

## 输出

```text
<run>/
├── config.json                    # 本次实际配置与 pipeline_version
├── summary.json                   # 数量、划分、XML 字符长度
├── preview.jpg                    # 各类场景预览
├── samples.jsonl                  # 相对路径、scene/group/split、源 geom ID
├── train.jsonl / val.jsonl / test.jsonl
└── scenes/<scene_id>/
    ├── source.xml                 # 程序化场景原文件；导入源路径记在 scene.json
    ├── scene.xml                  # 完整、自包含的平铺静态几何
    ├── scene.json                 # 源状态、group、geom 世界位姿
    └── views/000/
        ├── rgb.png
        ├── depth.png              # VLM 输入
        ├── depth_m.npy / depth_mm.png
        ├── segmentation.npy       # 源 geom ID，-1 为背景
        ├── camera.json
        ├── target.xml             # 当前视角的监督标签
        └── sample.json            # 当前视角记录、可见与选中的源 geom ID
```

`scene.json` 的 `geoms` 由 `geom_records` 记录源 geom 信息与快照世界位姿；样本中的 `visible_geom_ids`、`target_geom_ids` 和分割图使用源模型的 geom ID。这些信息用于筛选和核对，不进入 VLM 用户消息。`gNNNN` 是当前 XML 排序后的名称，不是源 ID；flat 版本不生成对象树或额外名称映射。

SFT JSONL 使用当前机器上的绝对图像路径，方便直接交给 ms-swift。将整个运行目录移动到另一台机器后执行 `pack`，重新生成路径：

```bash
uv run --locked physspec-datagen pack /path/to/dataset
uv run --locked physspec-datagen check /path/to/dataset --render-limit 32
```

`pack` 和 `check` 先读取 `config.json` 的 `pipeline_version`，当前必须为 `1.2.0`。版本不同或缺少该字段时会报错，需从原始场景重新执行 `generate` 或 `convert`。`pack` 只重建训练清单与图像路径，不转换标签，也不会给其他版本的数据配上当前提示词。

`check` 加载全部完整场景和 target XML，检查平铺标签结构、零自由度、图片/标签对应关系、场景组隔离，并对选中的样本重渲染深度。结果写入 `check.json`。不做 RGB 一致性比较，因为目标已经去掉外观。

检查保留全图原始深度 MAE/RMSE、前景 IoU；通过条件为有效区域 IoU、内部区域前景 IoU 大于 0.995，内部深度 RMSE 小于 2 mm。内部区域排除两次渲染中各 geom 的一像素边界：旋转对称体在规范化姿态后解析几何不变，但 MuJoCo 曲面的有限三角划分和不同 GL 后端会改变少数边缘像素。内部区域仍会暴露物体缺失或位移，边缘差异保留在原始指标中。单元测试另用 `mj_ray` 检查解析几何，避免仅靠渲染判定。

测试使用标准库 unittest：

```bash
MUJOCO_GL=egl uv run --locked python -m unittest discover -s tests -v
```

新增场景家族时，在 `scenes.py` 增加生成函数，并在 `FAMILIES` 和 `_GENERATORS` 中登记；新增数据源时，在 config 的 `sources` 中增加路径和时间。训练前按所选 Qwen processor 统计实际 input＋output token 长度；`summary.json` 的字符数不能替代 token 数。

# PhysSpec 数据管线 v1.2（flat）

目标是批量制备 `RGB + 深度图 + 相机标定 → 静态 MJCF XML` 训练对。标签直接来自 MuJoCo 当前状态；生成数据时不调用 VLM，也不使用图像拟合。

当前 `codex/xml-flat` 分支使用数据版本 `1.2.0`：动态场景先推进到指定时刻，再把各 geom 的世界位置和朝向直接写入 `<worldbody>`，输出可以独立加载到 MuJoCo。源 body 层级、质量、摩擦、关节和动力学行为不属于训练目标。已有嵌套实现保留在 `codex/xml-structured` 分支，数据版本为 `1.1.0`；分支切换见 [README](../README.md#xml-版本与分支)。

## 结构与职责

| 目录 | 职责 |
|---|---|
| `src/datagen/` | 程序化场景、静态几何导出、RGB-D 渲染、数据划分与训练清单写入 |
| `config/` | 场景家族、采样、渲染和划分配置 |
| `scripts/` | 环境配置、视频导出，以及数据验收脚本 `data/check_dataset.py` |
| `tests/` | 标准库 unittest 测试 |
| `outputs/` | 按日期和实验类别归档的生成数据 |

模块间直接传 MuJoCo model/data、NumPy 数组和普通 dict。配置为 JSON；没有服务、数据库、任务调度或完整性哈希。

`physspec-datagen generate` 根据 JSON 配置中的 `families` 和 `seed` 调用内置场景生成器。单场景重建使用独立的 `physspec-recon` 入口。数据集视角目录中的 `rgb.png`、`depth_m.npy` 和 `camera.json` 可作为重建方法输入。`physspec-recon prepare` 导出的 `reference/scene.xml` 保留外观，供单场景评估使用；datagen 的 `scene.xml`、`target.xml` 则是下述去外观的规范化训练标签。见 [单场景接口](../README.md#单场景重建接口)。

## 数据流

```text
按场景家族和 seed 建立生成任务
    → 在每个家族内按场景分配 train / val / test
    → 生成 MJCF，推进到 snapshot_seconds，运行 mj_forward
    → 读取 geom 世界位姿、规范化数字与排序
    → scene.xml：完整平铺静态几何
    → 分层采样相机，通过构图检查后保存 RGB-D + K + 外参 + geom segmentation
    → 根据可见性选择 target.xml
    → train.jsonl / val.jsonl / test.jsonl
```

每个视角是一条双图训练样本，不把多个视角拼在一个输入中。默认只输出至少有 1 个可见像素的 geom；部分遮挡的 geom 仍输出其完整基本体。完整静态场景另存在 `scene.xml`，便于后续改为多视角或全场景补全任务。`target_scope="all"` 可直接训练完整场景补全，但其中会包含单帧不可见结构。

程序化场景共有 20 个家族。`families` 明确选择需要生成的家族，每个家族生成 `scenes_per_family` 个实例；每个 seed 改变几何、尺寸和布局。

| 家族 | 场景内容 |
|---|---|
| `primitives` | 基本体组合 |
| `stairs` | 楼梯与平台 |
| `tabletop` | 桌面与物品 |
| `shelves` | 多层书架与物品 |
| `room` | 房间与家具 |
| `obstacles` | 障碍地形与平衡结构 |
| `articulated` | 门、摆和抽屉 |
| `stack` | 动态箱体堆叠 |
| `dining` | 餐桌、座椅与餐桌物品 |
| `living_room` | 客厅家具与摆设 |
| `bedroom` | 卧室家具与床边物品 |
| `office` | 办公桌、座椅与办公用品 |
| `kitchen` | 厨房台面、柜体与器具 |
| `workbench` | 工作台与工具物品 |
| `storage` | 仓储货架与箱体 |
| `display` | 陈列台与展品 |
| `containers` | 容器与内部物品 |
| `ramps` | 坡道与平台 |
| `railings` | 栏杆与支撑结构 |
| `columns` | 立柱与顶部结构 |

相机采样与可选外观随机化使用独立随机数流，因此外观扰动不改变相机候选序列。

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

每个场景拍摄严格等于 `views_per_scene` 的视角数。采样将环绕方位角划分为槽位，并结合三个俯角层分层覆盖，再在层内扰动相机方向与距离。Demo 使用 6 个视角，Pilot 使用 12 个视角，覆盖相同场景快照的不同方向和高度。

两份示例配置仅显式覆盖下面三项，其余相机参数使用生成器默认值：

```json
"view_sampling": {
  "elevation_degrees": [-40, -15],
  "min_content_fraction": 0.03,
  "max_attempts": 32
}
```

`elevation_degrees` 使用 MuJoCo 的相机 elevation 约定，负值对应向下俯看。采样还检查相机实际位姿：相机高于地面至少 0.15 m，视线斜向下，俯角不超过 50°。有墙的场景排除墙背面的观察位置，避免从墙外透过背面观察室内。

每个候选相机先渲染并检查构图：非房间墙体、非 plane 几何的可见像素至少占全图 3%，且至少看见两个内容 geom。房间墙体按 `*_wall` 或 `wall_*` 名称识别；收纳箱的侧板仍是有效内容。图像四周约 1% 宽的边框内，非 plane 前景像素不得超过全图的 0.5%，以排除明显裁切。未通过的候选会重试，每个视角最多尝试 `max_attempts` 次；仍不能满足条件时生成报错，不跳过视角或缩减样本数。

`sample.json` 和 `camera.json` 的 `view_sampling` 保存方位角、elevation、距离、分层编号与尝试次数；其 `quality` 保存实际相机高度、向下俯角、前景/内容/边框像素占全图比例，以及墙体内侧和场景包围球外侧检查结果。`summary.json.view_quality` 汇总整份数据的最小内容占比、最大边框占比、最小相机高度、俯角范围和拒绝候选数。

相机内参根据实际渲染视锥计算，像素中心从 `(0,0)` 开始。训练输入使用 OpenCV 坐标：X 右、Y 下、Z 前；`T_world_camera_cv` 将相机点变换到世界坐标。相机 JSON 另存实际渲染相机，供 XML 重渲染复用。提示词内标定保留 6 位小数，JSON 文件保留完整数值。

## 数据集划分与规模

`dataset_demo.json`：20 类 × 3 个场景 × 6 个视角，共 60 个场景、360 条 320×240 样本，用于检查管线。每类场景分配为 1 train、1 val、1 test，合计每个划分各 120 条样本。

`dataset_pilot.json`：20 类 × 125 个场景 × 12 个视角，共 2,500 个场景、30,000 条 640×480 样本。每类按场景划分 101/12/12，合计 24,240 train、2,880 val、2,880 test。

配置中的 `split` 依次指定 train、val 和 test 的比例。每个家族先按场景分配，再生成视角，因此同一场景的不同视角和外观扰动都归入同一划分。示例测试集包含同一场景家族下的未见 seed。改变场景总数会重新分配 split；做规模曲线时应固定一份独立验证/测试集，扩展训练集时排除这些 seed。

训练 JSONL 只有 messages 和两张输入图片；分割、完整几何 metadata 和参考 XML 不出现在用户消息里。assistant 内容是完整 XML，没有推理过程。v1.2 先制备 XML 主任务数据；通用视觉数据混合和模型训练不在当前管线内。

英文训练提示词的 `template` 是正文，`{calibration}` 和 `{depth_encoding}` 填入当前视角的标定与深度编码，`{scope}` 按配置的 `target_scope` 选用 `[scope]` 中的 `visible` 或 `all` 文案。编辑入口见[训练提示词模板](../src/datagen/training_prompt.toml)。

## 运行

先按 [README 环境配置](../README.md#环境配置) 安装 uv 和系统渲染库。以下命令在项目根目录执行：

```bash
uv sync --locked
uv run --locked physspec-datagen generate --config config/dataset_demo.json
uv run --locked physspec-datagen generate --config config/dataset_pilot.json --workers 2
```

`uv sync` 根据 `pyproject.toml` 和 `uv.lock` 创建 `.venv` 并安装项目，后续通过 `uv run --locked` 使用该环境，无需设置 `PYTHONPATH`。默认 Python 为 `.python-version` 中的 3.11，也支持更高版本。

`--workers` 按场景并行，每个 worker 创建自己的渲染上下文。先用 1–2 个 worker；相机视角在进程内复用同一 renderer。运行目录自动放在北京时间日期下，终端打印最终路径；也可以用 `--output` 指定一个新目录。

数据生成和检查均使用 EGL。多 GPU 环境可通过 `MUJOCO_EGL_DEVICE_ID` 选择设备。

## 输出

```text
<run>/
├── config.json                    # 本次实际配置与 pipeline_version
├── summary.json                   # 数量、划分、XML 字符长度
├── preview.jpg                    # 各类场景预览
├── samples.jsonl                  # 相对路径、scene/group/split、源 geom ID
├── train.jsonl / val.jsonl / test.jsonl
└── scenes/<scene_id>/
    ├── source.xml                 # 程序化生成的原始场景
    ├── scene.xml                  # 完整、自包含的平铺静态几何
    ├── scene.json                 # 源状态、group、geom 世界位姿
    └── views/000/
        ├── rgb.png
        ├── depth.png              # VLM 输入
        ├── depth_m.npy / depth_mm.png
        ├── segmentation.npy       # 源 geom ID，-1 为背景
        ├── camera.json            # 标定、实际渲染相机、采样质量
        ├── target.xml             # 当前视角的监督标签
        └── sample.json            # 当前视角记录、源 geom ID、采样质量
```

`scene.json` 的 `geoms` 由 `geom_records` 记录源 geom 信息与快照世界位姿；样本中的 `visible_geom_ids`、`target_geom_ids` 和分割图使用源模型的 geom ID。这些信息用于筛选和核对，不进入 VLM 用户消息。`gNNNN` 是当前 XML 排序后的名称，不是源 ID；flat 版本不生成对象树或额外名称映射。

`generate` 在生成数据时按划分写入 `train.jsonl`、`val.jsonl` 和 `test.jsonl`。每条样本的 `images` 依次列出 RGB 图和深度图，路径以 JSONL 所在目录为基准，例如 `scenes/tabletop_000000/views/000/rgb.png`。自定义训练加载器用 `jsonl_path.parent / image_path` 定位文件。如果训练工具按当前工作目录打开图片，就从数据目录启动训练。整目录搬迁后，可直接检查新位置：

```bash
uv run --locked python scripts/data/check_dataset.py /path/to/dataset --render-limit 32
```

验收脚本要求 `config.json` 的 `pipeline_version` 为 `1.2.0`。需要重新生成程序化数据时，使用对应的场景家族和采样配置运行 `generate`。

验收脚本加载全部场景 XML 和 target XML，核对平铺标签结构、零自由度、图片与标签的对应关系，以及场景组是否跨数据划分。`--render-limit` 控制重渲染深度的样本数上限，默认 16，设为 0 时只执行前面的全量检查。结果写入数据目录的 `check.json`。

检查保留全图原始深度 MAE/RMSE、前景 IoU；通过条件为有效区域 IoU、内部区域前景 IoU 大于 0.995，内部深度 RMSE 小于 2 mm。内部区域排除两次渲染中各 geom 的一像素边界：旋转对称体在规范化姿态后解析几何不变，但 MuJoCo 曲面的有限三角划分和不同 GL 后端会改变少数边缘像素。内部区域仍会暴露物体缺失或位移，边缘差异保留在原始指标中。单元测试另用 `mj_ray` 检查解析几何，避免仅靠渲染判定。

测试使用标准库 unittest：

```bash
MUJOCO_GL=egl uv run --locked python -m unittest discover -s tests -v
```

新增场景家族时，在 `scenes.py` 增加生成函数，在 `FAMILIES` 和 `_GENERATORS` 中登记名称，再将名称加入配置的 `families` 列表。训练前按所选 Qwen processor 统计实际 input＋output token 长度；`summary.json` 的字符数不能替代 token 数。

# PhysSpec 数据管线 v1.1

目标是批量制备 `RGB + 深度图 + 相机标定 → 静态 MJCF XML` 训练对。标签直接来自 MuJoCo 当前状态；生成数据时不调用 VLM，也不使用图像拟合。

v1.1 处理单帧几何：动态场景先推进到指定时刻，再把对象及其父子关系写入无关节的嵌套 XML。对象位置采用父坐标系中的相对坐标，重新加载后恢复快照的世界几何。输出可以独立加载到 MuJoCo。质量、摩擦、关节和动力学行为不属于本版训练目标。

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

`physspec-datagen` 是批量数据生成与检查的命令行入口。单场景重建使用独立的 `physspec-recon` 入口。数据集视角目录中的 `rgb.png`、`depth_m.npy` 和 `camera.json` 可作为重建方法输入。带外观的参考 XML 和前景掩码由 `physspec-recon prepare` 导出，供单场景评估使用。见 [单场景接口](../README.md#单场景重建接口)。

## 数据流

```text
程序化场景 / 已有基本体 MJCF（可含 include、材质与纹理）
    → 按场景 group 分配 train / val / test
    → 加载、推进到 snapshot time、mj_forward
    → 对象分组、父关系与相对坐标规范化
    → scene.xml：完整嵌套静态几何
    → 多视角 RGB-D + K + 相机外参 + geom segmentation
    → 根据可见性选择 target.xml
    → train.jsonl / val.jsonl / test.jsonl
```

每个视角是一条双图训练样本，不把多个视角拼在一个输入中。默认只输出至少有 1 个可见像素的 geom；部分遮挡的 geom 仍输出其完整基本体。完整静态场景另存在 `scene.xml`，便于后续改为多视角或全场景补全任务。`target_scope="all"` 可直接训练完整场景补全，但其中会包含单帧不可见结构。

程序化场景覆盖基本体组合、楼梯、桌面物品、书架、房间家具、障碍地形、门/摆/抽屉、动态箱体堆叠。每个 seed 改变几何、尺寸和布局。相机随机化与可选外观随机化产生不同观测。

已有 MJCF 通过 MuJoCo 自身处理 include、材质、纹理和 body 层级，源文件可以包含用于外观的 `<asset>`。导出仅支持 plane、sphere、capsule、cylinder、ellipsoid、box 六种基本体，移除外观资源，标签不含 `<asset>`。场景中出现 mesh 或 heightfield（`hfield`）几何时会明确报错，不会隐式省略或拟合成基本体。flex、skin、plugin 和正交相机尚不支持。

## 标签规范化

嵌套描述增加了三个需要统一的选择：哪些 geom 属于同一对象、对象以谁为父节点、对象坐标系放在哪里。仅统一缩进和属性顺序仍会得到大量等价 XML。当前规则固定这些选择，再固定数字、排序与名称。确定性针对给定的对象分组、关系和可见集合；相同表面几何本身不能唯一决定“这是一张桌子”或“这个瓶子属于哪个支撑物”。

### 1. 对象与父关系

- 源 body 中直接包含的非 plane geom 组成一个对象；子 body 的 geom 不合并到父对象。源 worldbody 中直接包含的每个非 plane geom 各自成为一个对象。所有 plane 直接放在输出 worldbody 下。
- 没有自身非 plane geom 的组织节点被折叠。对象的初始父节点为源树中最近的、具有自身几何的祖先对象；不存在时放在 worldbody 下。原始 body 的坐标原点、旋转和名称均不直接复制。
- 桌面和书架场景的生成器将物品生成为独立子 body，保留桌子—物品、书架—物品的对象关系。导入场景中，如果所有 geom 原本都属于同一个 body，导出器不会根据外观自动拆出多个语义对象。
- 仅对没有源对象父节点的根对象，根据当前快照的接触补充支撑父节点。候选接触要求 `abs(dist) <= 0.005 m`、接触法向的 `abs(normal_z) >= 0.5`，且候选父对象自身 AABB 中心至少比子对象中心低 `1e-6 m`。距离取绝对值，因此也排除超过 5 mm 的穿透。多个候选先按舍入到 6 位小数的绝对距离升序、绝对法向 z 分量降序比较，再按父对象几何与源子树信息排序；排除会形成环的关系，没有符合条件的接触时保持根对象。

源父关系表达相对参照，不一定都是支撑；接触推断也是当前快照中的规则判定，不是完整的语义识别。MuJoCo 通常不会为同属 world 焊接刚体的独立静态对象生成相互接触，因此补边只在当前 `data.contact` 存在证据时执行；静态桌子和瓶子若只有并列位置，仍需源 body 层级来表达支撑，桌面和书架生成器已经提供该层级。一个对象可能同时接触多个支撑物，XML 树仍只选一个父节点。无关节的 body 会把父子相对位置固定下来，这里描述的是静态快照。

### 2. 对象原点与相对位置

世界坐标单位为米，+Z 向上。每个对象的原点取其**自身 geom 的世界轴对齐包围盒（AABB）底面中心**，不包括子对象；所有 body 的坐标轴统一与世界轴平行，省略恒等 `quat`。原点由几何重新计算，不沿用源文件自行选择的 body 原点。

设对象原点为世界坐标 `a_i`、父对象原点为 `a_parent`、geom 中心为世界坐标 `p_g`，则：

```text
根对象 body.pos = a_i
子对象 body.pos = a_i - a_parent
对象内 geom.pos = p_g - a_i
worldbody 下的 plane.pos = plane 的世界位置
```

geom 的朝向由 `quat` 表达，采用 wxyz 顺序。因为所有 body 坐标轴与世界轴一致，geom 的局部朝向也就是规范化后的世界朝向。`size` 沿用 MuJoCo 定义，例如 box 的三个数是半尺寸，cylinder 的两个数是半径和半高度。

例如，桌面下表面位于世界高度 0.72 m，厚度 0.08 m；瓶底位于桌面上表面 0.80 m。下面用一个 box 表示桌面、一个 cylinder 表示瓶子，省略桌腿：

```xml
<mujoco model="static_scene">
  <worldbody>
    <body name="b0000" pos="1 2 0.72">
      <geom name="g0000" type="box" pos="0 0 0.04" quat="1 0 0 0" size="0.6 0.4 0.04" />
      <body name="b0001" pos="0.2 -0.1 0.08">
        <geom name="g0001" type="cylinder" pos="0 0 0.1" quat="1 0 0 0" size="0.04 0.1" />
      </body>
    </body>
  </worldbody>
</mujoco>
```

`b0001.pos` 是瓶底相对桌面下表面中心的偏移，瓶底世界坐标为 `(1.2, 1.9, 0.8)`。若桌腿也归在桌子对象中，桌子 AABB 底面会落在桌脚高度，瓶子的相对 z 值随之改变；规则始终使用完整的自身几何包围盒。

### 3. 数字、排序与可见性

- 标签仅允许 plane、sphere、capsule、cylinder、ellipsoid、box；不含 `<asset>`、资源引用、外观、灯光、相机、质量、摩擦、关节或控制器。
- 先量化 geom 的世界 pos、size、quat，再用量化后的几何计算 AABB 和对象原点；原点也量化后再相减形成相对位置，减少 XML 重载时的原点漂移，并避免沿深层树逐级舍入造成位置误差累积。数值最多保留 6 位小数，去除末尾零和负零。
- 四元数统一符号，并通过归一化、舍入选择稳定代表；sphere 姿态统一为 identity，cylinder/capsule 固定绕轴姿态和轴符号后同样选择稳定代表。box/ellipsoid 的等价轴置换尚未进一步归并。
- worldbody 中先写 plane，再写对象；plane 按 pos、size、quat 排序。每个 body 中先写自身 geom，再写子 body；同层 geom 按类型、舍入后的局部 pos、size、quat 排序。兄弟 body 依次比较世界原点的 x/y/z、自身局部几何信息和递归子树信息。排序不使用源 ID 或源名称。
- 按深度优先遍历分别连续命名 body 为 `b0000`、`b0001`，geom 为 `g0000`、`g0001`。属性顺序固定、缩进为两个空格。
- `target_scope="visible"` 仍按 geom 可见性筛选。没有保留自身 geom 的父对象被折叠，其可见后代提升到最近仍保留的祖先；不会为维持树结构补入不可见的支撑物。对象原点只由当前标签保留的自身 geom 计算，因此不同视角的对象原点、相对坐标和树结构都可能变化。

同一几何的颜色和光照变化不会改变标签。保持分组和父关系不变、仅改变源 body/geom 声明顺序时，标签保持一致。重新分组或修改父关系会改变标签，即使渲染几何相同；嵌套结构现在也是训练目标的一部分。

### 4. 对训练比较的影响

assistant 标签仍是完整 XML，可以沿用自回归 token cross-entropy。规范化减少了属性顺序、缩进、原点和命名带来的多解；它不消除对象分组、父关系和未归并的几何对称性造成的多解。

如果后续引入匹配损失，应先解析对象树，比较对象几何及父节点关系，再对同一父节点下的无序子对象做匹配。不能把所有 geom 全局重排后视为相同标签，否则“瓶子以桌子为父节点”与“瓶子直接位于 worldbody 下”的关系差异会被忽略。重渲染和世界几何匹配仍可衡量重建质量，但不能单独检验关系树是否正确。当前管线只生成训练对，尚未实现训练或匹配损失。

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

训练 JSONL 只有 messages 和两张输入图片；分割、完整几何 metadata 和参考 XML 不出现在用户消息里。assistant 内容是完整 XML，没有推理过程。v1.1 先制备 XML 主任务数据；通用视觉数据混合和模型训练不在当前管线内。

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
├── samples.jsonl                  # 相对路径、scene/group/split、可见 geom ID、对象映射
├── train.jsonl / val.jsonl / test.jsonl
└── scenes/<scene_id>/
    ├── source.xml                 # 程序化场景原文件；导入源路径记在 scene.json
    ├── scene.xml                  # 完整、自包含的嵌套静态几何
    ├── scene.json                 # 源状态、group、geom 世界位姿、完整对象映射
    └── views/000/
        ├── rgb.png
        ├── depth.png              # VLM 输入
        ├── depth_m.npy / depth_mm.png
        ├── segmentation.npy       # 源 geom ID，-1 为背景
        ├── camera.json
        ├── target.xml             # 当前视角的监督标签
        └── sample.json            # 当前视角记录与标签对象映射
```

`scene.json` 和每条样本记录的 `objects` 保存 XML 对象与源场景的对应关系：`name` 是输出 body 名称，`parent` 是父 body 名称或 `world`，`origin_world_m` 是规范化原点，`source_body_id` 与 `geom_ids` 指向源模型。`relation` 为 `world`（根对象）、`source`（源对象父关系）、`contact`（接触推断）或 `ancestor`（可见性筛选后提升到保留的祖先）。这些字段用于核对标签，不进入 VLM 输入。

SFT JSONL 使用当前机器上的绝对图像路径，方便直接交给 ms-swift。将整个运行目录移动到另一台机器后执行 `pack`，重新生成路径：

```bash
uv run --locked physspec-datagen pack /path/to/dataset
uv run --locked physspec-datagen check /path/to/dataset --render-limit 32
```

v1.1 的嵌套标签与 v1.0 的平铺标签采用不同格式。已有数据需要从原始场景重新执行 `generate` 或 `convert`。`pack` 先读取 `config.json` 的 `pipeline_version`，当前必须为 `1.1.0`；版本不同或缺少该字段时会报错要求重新生成，在此之前不会写入训练清单。它不会转换旧标签，也不会把旧标签静默配上新的嵌套提示词。

`check` 加载全部完整场景和 target XML，检查嵌套标签结构、零自由度、图片/标签对应关系、场景组隔离，并对选中的样本重渲染深度。结果写入 `check.json`。不做 RGB 一致性比较，因为目标已经去掉外观。

检查保留全图原始深度 MAE/RMSE、前景 IoU；通过条件为有效区域 IoU、内部区域前景 IoU 大于 0.995，内部深度 RMSE 小于 2 mm。内部区域排除两次渲染中各 geom 的一像素边界：旋转对称体在规范化姿态后解析几何不变，但 MuJoCo 曲面的有限三角划分和不同 GL 后端会改变少数边缘像素。内部区域仍会暴露物体缺失或位移，边缘差异保留在原始指标中。单元测试另用 `mj_ray` 检查解析几何，避免仅靠渲染判定。

测试使用标准库 unittest：

```bash
MUJOCO_GL=egl uv run --locked python -m unittest discover -s tests -v
```

新增场景家族时，在 `scenes.py` 增加生成函数，并在 `FAMILIES` 和 `_GENERATORS` 中登记；新增数据源时，在 config 的 `sources` 中增加路径和时间。训练前按所选 Qwen processor 统计实际 input＋output token 长度；`summary.json` 的字符数不能替代 token 数。

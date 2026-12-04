# 历史实验记录

本页保留环境与重建实验的输入、结果和解释范围。链接指向项目的 `outputs/` 本地归档，产物不随 Git 上传；具体运行记录可能包含当时的执行环境信息。当前安装和运行方式见 [README](../README.md)。

## MuJoCo 与静态导出（2026-12-01）

首次 headless 验证使用 Python 3.11.5、MuJoCo 4.0.1、NVIDIA RTX 4090 和驱动 580.82.09，在未设置 `DISPLAY` 时通过 EGL 导出视频。仿真步长 0.002 秒，4,000 步共 8 秒，观测到接触，状态有限，数值警告为零。视频为 960×640、30 FPS、240 帧 H.264；完整解码及独立 `ffprobe` 核对通过。见 [验证报告](../outputs/2026-12-01/mujoco_smoke/105514_smoke/validation.json)。

在 0.6 秒处导出静态场景，显式将运行时 body pose 转为父坐标系下的 `pos/quat` 并移除关节；`mj_saveLastXML` 本身不保存 `MjData.qpos` 对应的当前位姿。输出有 11 个 geom，`nq=nv=njnt=0`；重载前后的 RGB 与有效深度逐像素一致，继续模拟 100 步后几何位姿不变。参考 XML 自对照的 RGB/深度误差为 0、轮廓 IoU 为 1。见 [静态导出](../outputs/2026-12-01/static_scene/110711_smoke/validation.json)和[评估自对照](../outputs/2026-12-01/evaluation/110825_static_self/evaluation.json)。

这组参考目录包含保留外观的 `scene.xml`、RGB、float32 米制深度、uint16 毫米深度、深度预览、相机标定及有效/前景掩码。深度为正的光轴深度；相机局部轴为 +X 右、+Y 上、−Z 前，图像 u 右、v 下，反投影约定写入 `camera.json`。

## DeepSeek 重建（2026-12-01）

三次请求均使用同一 RGB、深度预览、相机标定和 24×16 米制深度采样，不发送参考 XML、尺寸位姿标签或掩码。返回模型名为 `deepseek-flash`，prompt SHA-256 为 `ac9573a1452c08c9798508855971872cac73785321b700264823d5c4bf2be0a1`。

| 推理模式 | 输出 token 上限 | 实际输出 token | 耗时 | 结果 |
|---|---:|---:|---:|---|
| high | 8,192 | 8,192 | 51.8 秒 | `finish_reason=length`，未输出 XML |
| high | 32,768 | 32,768 | 202.8 秒 | `finish_reason=length`，未输出 XML |
| none | 8,192 | 966 | 4.8 秒 | `finish_reason=stop`，输出完整 XML |

第三次 [原始 XML](../outputs/2026-12-01/deepseek_reconstruction/111309_none_8192/predicted.xml) 未经人工修正，直接通过编译，包含 11 个 geom，`nq=nv=0`，模拟 250 步（0.5 秒）后位姿不变且无数值警告。统一相机与光照后的结果：

| 指标 | 结果 |
|---|---:|
| 非平面物体轮廓 IoU | 3.18% |
| 共同有效深度 MAE / RMSE | 0.179 / 0.560 m |
| 前景并集内共同有效深度 MAE / RMSE | 1.106 / 1.390 m |
| 前景交集 / 并集像素 | 1,794 / 56,483 |
| RGB MAE（0–255） | 39.97 |

模型生成了台阶、球、箱体和摆的基本部件，但尺度、位置和布局偏差明显。这次验证了生成与执行流程；全图深度误差受大面积地面影响，物体重建质量需结合前景误差与轮廓 IoU 判断。见 [完整指标](../outputs/2026-12-01/evaluation/111330_deepseek_none_8192/evaluation.json)和[对比图](../outputs/2026-12-01/evaluation/111330_deepseek_none_8192/comparison.png)。

## 助手读取 RGB-D（2026-12-01）

**稠密深度拟合。** 助手先从 RGB 与深度识别基本体，再使用完整 `depth_m.npy` 和标定反投影、拟合平面/球面/圆柱面，生成 11 个 geom。生成阶段未重新读取参考 XML 或物体标签，生成后未根据评估残差调整参数，但上下文已有场景讨论，不属于严格盲测。首版 XML 编译及静态检查通过，固定视角轮廓 IoU 为 98.99%，前景并集深度 MAE 为 0.01964 m；纹理、反射和颜色仍有差异。它使用的深度与求解流程不同于 DeepSeek 请求，不能直接比较模型能力。见 [测量与重建记录](../outputs/2026-12-01/assistant_reconstruction/114927_rgbd_primitives/README.md)。

**两图直接生成。** 全新上下文中只提供 RGB 和深度预览，不提供标定、原始米制深度或物体参数；生成时没有代码计算、反投影、拟合、优化或渲染反馈。首次 XML 未修补，直接通过编译与静态检查；保留生成的相机、灯光和几何后，轮廓 IoU 为 86.60%，RGB MAE 为 13.087。由于输入没有绝对尺度标定，不报告米制深度误差。见 [输入协议与首稿](../outputs/2026-12-01/assistant_reconstruction/141856_image_only_direct/README.md)。

后验替换实验中，“生成”指模型 XML 的相机或几何，“参考”指原场景对应参数：

| 渲染组合 | 轮廓 IoU |
|---|---:|
| 生成相机＋生成几何 | 86.60% |
| 参考相机＋生成几何 | 76.42% |
| 生成相机＋参考几何 | 78.25% |
| 参考相机＋参考几何 | 99.93% |

单独替换一项后评分下降，表明生成的相机与几何存在补偿。最后一行同时替换了相机和几何，不能证明原生成几何已经准确。原始 XML 与首次评分未改变。见 [参数与轮廓误差诊断](../outputs/2026-12-01/evaluation/145750_image_only_xml_diagnosis/README.md)。

**加入相机输入。** 同一两图分别增加相机位姿、或位姿与 FOV=42°，各生成一次独立首稿，均无代码求解和渲染反馈。原样 XML 通过编译、静态性和相机参数合规检查；IoU 分别为 92.15% 和 84.71%，历史两图首稿为 86.60%。完整相机组的前景共同有效深度 MAE 为 0.26973 m。每个条件只有一次输出，不能据此判断 FOV 的稳定影响。见 [相机输入实验](../outputs/2026-12-01/evaluation/172258_camera_input_comparison/README.md)。

## 真实 RGB-D 重建（2026-12-01）

使用 TUM `freiburg3_long_office_household` 的 RGB-D 样例、公开相机内参和完整米制深度，经 agent 视觉分解、数值拟合与渲染反馈生成独立 MJCF。重复拟合得到字节一致的 XML；MuJoCo 加载 188 个基本体并输出 RGB、深度和 8 秒绕视视频。

共同有效像素的深度误差中位数为 1.64 cm、MAE 为 11.78 cm，79.68% 小于 5 cm。这些是包含远处背景的输入拟合误差；椅子轮廓、透明物体和隐藏结构仍有近似。见 [完整记录与 XML](../outputs/2026-12-01/rgbd_reconstruction/203027_tum_office_primitives/README.md)、[RGB-D 对比](../outputs/2026-12-01/evaluation/203027_tum_office_rgbd/comparison.png)和[绕视视频](../outputs/2026-12-01/evaluation/203027_tum_office_rgbd/orbit.mp4)。

上述一次性拟合、相机消融和 smoke 检查脚本已经删除，输入、XML、指标与视频仍在归档中。当前通用视频入口仅负责导出视频。

## 数据管线 v1.0（2026-12-03）

| 运行 | 数据量 | 已完成检查 |
|---|---|---|
| Demo | 24 个场景、48 条 320×240 样本 | 全部 48 条重渲染通过 |
| 已有场景导入 | 3 条样本，包含不同快照和外部资源 | 全部 3 条重渲染通过 |
| Pilot | 1,000 个场景、4,000 条 640×480 样本 | 全部场景与 target XML 加载通过，抽查 128 条重渲染通过 |

Pilot 按场景分组，3,232 train、384 val、384 test，组间无交叉；8 个场景家族各 125 个场景。完整生成数据与摘要按各次运行归档，见 [数据记录](../outputs/2026-12-03/README.md)。这些检查验证标签导出与观测的对应关系，不是 VLM 微调或泛化评测结果。

## uv 环境验证（2026-12-04）

使用 uv 0.13.12、Python 3.11.18 和 `uv.lock` 从空环境安装，采用 OSMesa 软件渲染。22 项单元测试通过；Demo 的 24 个场景、48 条样本全部通过 XML 编译和重渲染检查。静态 XML 自对照的 RGB、深度误差为 0，轮廓 IoU 为 1；320×240、10 FPS 的 MP4 成功导出并完整解码 4 帧。

同时验证了锁文件一致性、依赖兼容性、非项目目录下的安装与入口脚本，以及 bash/zsh 激活。DeepSeek 仅检查离线提示词构建，没有调用 API。命令与环境版本见 [验证摘要](../outputs/2026-12-04/maintenance/111839_uv_environment/summary.json)，单元测试输出见 [测试日志](../outputs/2026-12-04/maintenance/111839_uv_environment/unittest.log)。

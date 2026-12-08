# VLM 微调

`src/finetune/` 与 `src/datagen/` 同级，通过 ms-swift 的 SFT 接口训练。输入直接使用 datagen 的 `messages` + `images` JSONL；训练目标是 assistant 中的规范化 MJCF XML。

## 独立环境

在训练服务器上安装，原有 datagen `.venv` 不变：

```bash
bash scripts/env/setup_vlm.sh
source scripts/env/activate_vlm.sh
```

`requirements/vlm.txt` 声明必要依赖及兼容下限，不统一锁定 4090、B300、A800 的软件版本。Python 和 PyTorch wheel 源可按服务器选择，例如：

```bash
bash scripts/env/setup_vlm.sh \
  --python 3.11 \
  --torch-index-url https://download.pytorch.org/whl/cu130
```

需要约束某台机器的依赖时，将版本要求写入该机器的 constraints 文件，传入 `--constraint /path/to/constraints.txt`。CUDA wheel 必须与服务器驱动匹配，安装入口不根据 GPU 型号猜测版本。不要用 datagen 的 `uv run --locked` 启动训练；激活训练环境后使用 `python -m finetune` 或 `physspec-finetune`。

训练环境以 editable 模式安装项目和训练依赖；包管理器会一并满足项目的基础依赖，但不会更改 datagen 环境。训练模块不导入 datagen 或 MuJoCo。

## 配置与覆盖

默认配置：[`config/finetune/qwen3_vl_4b_lora.json`](../config/finetune/qwen3_vl_4b_lora.json)。

默认数据路径指向 Delta 的 `pilot_flat` 数据。训练读取 JSONL 中已有的提示词和 XML；切换 Git 分支不会改变训练标签。训练 structured XML 时，同时覆盖 `dataset.train` 和 `dataset.validation`，指向独立生成的 structured 数据。

| 配置区域 | 内容 |
|---|---|
| `name` | 实验名称，用于自动创建输出目录 |
| `dataset.train` / `dataset.validation` | 训练、验证 JSONL，支持单路径或路径列表 |
| `dataset.train_limit` / `dataset.validation_limit` | 每个 split 使用的前 N 条样本；`null` 为全部，仅建议短验证时限制 |
| `env` | 本次训练显式设置的环境变量，例如 `CUDA_VISIBLE_DEVICES` |
| `swift` | ms-swift 原生 `SftArguments` 参数 |

路径相对于启动命令的当前工作目录，建议始终在项目根目录启动；JSONL 内的相对图片路径则相对于**各自 JSONL 所在目录**。输入图片清单会转换到实验目录下的绝对路径副本，原始清单不修改。

重复 `--set KEY=VALUE` 可覆盖字段，后面的同名覆盖优先。值按 JSON 解释，普通字符串也可直接填写：

```bash
CUDA_VISIBLE_DEVICES=0 python -m finetune \
  --config config/finetune/qwen3_vl_4b_lora.json \
  --set swift.learning_rate=5e-5 \
  --set swift.lora_rank=32 \
  --set swift.lora_alpha=64 \
  --set 'swift.target_modules=["q_proj","v_proj"]' \
  --set dataset.train=/path/to/data/train.jsonl \
  --set dataset.validation=/path/to/data/val.jsonl \
  --set swift.model=/path/to/Qwen3-VL-4B-Instruct
```

`swift` 区域可增加框架支持的参数；训练前检查当前安装的 ms-swift 是否识别该名称。输出目录、版本子目录和数据清单由项目入口管理，通过 `--output-dir` 或 `dataset` 设置，不能在 `swift` 中重复配置。

`--dry-run` 准备并检查数据、保存合并配置，不加载模型或启动训练。实际训练才会解析框架完整默认参数。每次使用新输出目录，已有非空目录不会覆盖。

## 默认训练策略

- BF16，SDPA，LLM-only LoRA；`freeze_vit=true`、`freeze_aligner=true`。`freeze_llm=false` 允许在语言模型上添加 LoRA，基座参数仍由 PEFT 冻结。
- `loss_scale=last_round`，监督最后一条 assistant XML。
- 两张图片分别为 RGB 和编码深度；`model_kwargs.image_max_token_num=512` 限制每图视觉 token。原始深度 NPY 不作为数值矩阵输入。
- `max_length=8192`，`strict=true`、`truncation_strategy=delete`：当前 ms-swift 将超长样本报错，不静默截断 XML。
- 每卡 batch size 1，梯度累积 16。有效 batch 为每卡 batch × 梯度累积 × GPU 数量；多卡时应据此调整。
- 显式使用 datagen 的验证划分，不重新随机拆分训练集；测试集不参与训练。

默认配置是起始方案，尚不代表完成重建质量验证或数据配比实验。当前不自动混入通用数据。加入其他 JSONL 时可以传路径列表，实际比例由清单行数决定，未实现额外的加权采样策略。

## 短训练验证

下面在真实训练和验证清单上取少量样本，执行 3 次优化更新、验证和 checkpoint 保存：

```bash
CUDA_VISIBLE_DEVICES=0 python -m finetune \
  --config config/finetune/qwen3_vl_4b_lora.json \
  --set dataset.train_limit=8 \
  --set dataset.validation_limit=2 \
  --set swift.max_steps=3 \
  --set swift.gradient_accumulation_steps=1 \
  --set swift.logging_steps=1 \
  --set swift.eval_steps=1 \
  --set swift.save_steps=1 \
  --set swift.dataloader_num_workers=0 \
  --set 'swift.report_to=[]'
```

这验证加载、反向传播、参数更新和保存流程；不能用于判断模型已经学会场景重建。

从中途 checkpoint 恢复时使用新的实验目录，并保留原训练的总步数目标。例如原计划训练 3 步，从第 2 步恢复：

```bash
CUDA_VISIBLE_DEVICES=0 python -m finetune \
  --config config/finetune/qwen3_vl_4b_lora.json \
  --set swift.resume_from_checkpoint=/path/to/experiment/checkpoint-2 \
  --set swift.max_steps=3
```

恢复时应保持模型、LoRA 结构、训练数据及相关训练参数一致；短训练的恢复也要沿用相同的样本限制和梯度累积设置。

`max_steps` 是总目标，不是额外步数。已经完成 cosine 调度的 checkpoint 可能保存了零学习率；延长训练需要重新设计学习率计划，不能只增加总步数。

## 实验目录

单机多卡由同一入口启动，例如：

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m finetune \
  --config config/finetune/qwen3_vl_4b_lora.json \
  --nproc-per-node 2
```

入口先准备一次实验目录，再启动内部 `torchrun`；不要在外部再包一层 `torchrun`。本入口支持单机多卡，不提供多机调度。

默认使用 `outputs/YYYY-MM-DD/finetune/<时间>_<名称>/`，也可通过 `--output-dir` 指定新目录。

| 文件 | 含义 |
|---|---|
| `source_config.json` | 加载的基础配置 |
| `overrides.json` | 命令行覆盖记录 |
| `resolved_config.json` | 合并并解析路径后的项目配置 |
| `args.json` | ms-swift 解析后的完整参数，包括默认值和派生值 |
| `training_args.json` | 实际 Transformers Trainer 参数 |
| `dataset_manifest.json` | 数据来源、样本数量、哈希和准备结果 |
| `data/*.jsonl` | 本次训练使用的图片绝对路径清单 |
| `environment.json` | 实际 Python、依赖、CUDA、GPU 等环境信息 |
| `command.json` | 实际训练子进程命令、工作目录及进程数 |
| `train.log` | 训练进程输出 |
| `status.json` / `result.json` | 执行状态和训练结果 |
| `checkpoint-*` | LoRA 权重及框架保存的训练恢复状态 |

参数优先级是：配置文件 → 命令行覆盖 → 框架解析默认值。检查本次实际参数时先看 `resolved_config.json`，完整列表看 `args.json` 和 `training_args.json`。

官方参考：[Qwen3-VL 微调实践](https://swift.readthedocs.io/en/latest/BestPractices/Qwen3-VL-Best-Practice.html)、[ms-swift 参数说明](https://swift.readthedocs.io/en/latest/Instruction/Command-line-parameters.html)。

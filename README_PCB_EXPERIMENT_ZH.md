# PCB 少样本缺陷生成实验手册（本项目改进版）

本文记录当前 PCB 数据上的完整实验流程、代码改动、运行命令和验证结果。原论文与官方仓库说明仍保留在项目的 `README.md` 中。

### 1. 实验目标与当前数据

目标：使用少量真实缺陷图和已有缺陷 mask，在正常 PCB 图上生成可用于缺陷检测训练的合成样本。

当前数据统计：

| 数据 | 数量 | 目录 |
|---|---:|---|
| 正常图 | 127 | `data/mvtec/pcb/train/good` |
| 真实缺陷图 | 73 | `data/mvtec/pcb/test/GE2-C` |
| 真实缺陷 mask | 73 | `data/mvtec/pcb/ground_truth/GE2-C` |
| 推理 mask 池 | 73 | `generated_mask/pcb/GE2-C` |

图像原始尺寸为 `554×522`，类别名为 `pcb`，缺陷名为 `GE2-C`。`name-anomaly.txt` 内容应为：

```text
pcb+GE2-C
```

标准目录结构：

```text
data/mvtec/pcb/
├── train/good/                  # 正常图
├── test/GE2-C/                  # 真实缺陷图
├── ground_truth/GE2-C/          # 真实缺陷 mask
└── manifest.json                # 标准化文件与原始文件的映射

generated_mask/pcb/GE2-C/        # 生成时使用的现有 mask
```

`manifest.json` 仅用于追溯标准化前后的文件来源。当前结构检索不使用原始文件名规律，也不将 `R0C0/R0C1/R1C0/R1C1` 等字符串作为视角、位置或分组约束。

### 2. 环境和预训练模型

项目环境：

```powershell
conda activate video
cd D:\TCL\anomalydiffusion-master\anomalydiffusion-master
```

当前环境已按 8 GB 显存配置，关键设置位于：

```text
configs/latent-diffusion/anomalydiffusion-8gb.yaml
```

主要配置：

```yaml
batch_size: 1
precision: 16
accumulate_grad_batches: 4
gradient_clip_val: 1.0
lightweight_spatial_encoder: true
```

基础 LDM 权重必须存在：

```text
models/ldm/text2img-large/model.ckpt
```

检查环境与 GPU：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
Test-Path .\models\ldm\text2img-large\model.ckpt
```

### 3. 数据标准化

原始数据位于：

```text
data/true/      # 正常样本
data/detect/    # 含缺陷样本和空标注正常样本
```

标准化脚本：

```text
scripts/prepare_pcb_mvtec.py
```

脚本执行的操作：

1. 将 `data/true` 中的空标注图加入正常池。
2. 将 `data/detect` 中的 117 张空标注图加入正常池。
3. 将非空标注图放入 `test/GE2-C`。
4. 根据 JSON polygon 生成二值 mask。
5. 将文件统一保存为三位数字编号的 PNG。
6. 写入 `manifest.json` 以保留原始来源。

首次构建时运行：

```powershell
python scripts\prepare_pcb_mvtec.py `
  --source_root .\data `
  --output_root .\data\mvtec `
  --category pcb `
  --anomaly GE2-C
```

注意：脚本检测到 `data/mvtec/pcb` 已存在时会主动停止，避免误覆盖当前数据。现有数据已经完成标准化，通常不需要再次执行。

### 4. 原始方案的问题

初始实验将整张 `554×522` 图像缩放为 `256×256`：

```text
554×522 整图 → resize → 256×256
```

主要问题：

1. 图像像素数下降到约四分之一，PCB 走线和缺陷变模糊。
2. 小 mask 缩放后像素过少，例如某个 mask 从 738 像素降为约 169 像素。
3. VAE 重建会改变 mask 外背景；早期样例 mask 外平均像素差约为 27.48。
4. 正常图随机配对会让 mask 落在结构不相似的 PCB 区域。
5. 二值硬粘贴导致缺陷边缘像贴纸。
6. 1000 step 模型能够运行，但缺陷颜色和材质学习不稳定。

### 5. 改进一：训练阶段使用原生 256×256 patch

训练不再缩放整图，而是根据真实 mask 在原图中直接裁剪：

```text
554×522 原图
→ 找到 mask 包围框
→ 计算缺陷中心
→ 从原始像素中裁剪 256×256
→ 图像和 mask 同步裁剪
```

核心函数：

```python
crop_native_patch_around_mask(img, mask, patch_size=256)
```

裁剪框计算方式：

```python
ys, xs = np.where(mask >= 127.5)
center_x = (xs.min() + xs.max()) / 2
center_y = (ys.min() + ys.max()) / 2

left = clip(center_x - 128, 0, width - 256)
top = clip(center_y - 128, 0, height - 256)
right = left + 256
bottom = top + 256
```

该模式不会对裁剪结果再次 resize，因此 PCB 纹理和缺陷尺寸保持原始像素尺度。靠近边界的缺陷会将裁剪框固定到图像边缘，仍保证输出为严格的 `256×256`。

训练开关：

```text
--native_patch_training
```

开启后还会：

- 使用全部 73 张真实缺陷图，而不是原代码中的前约三分之一；
- 关闭会改变尺寸的数据增强；
- 验证集也使用相同的原生 patch 裁剪方式；
- 保留旧模型，使用单独实验目录保存新权重。

当前 `repeats=20`，因此训练集长度为：

```text
73 × 20 = 1460 samples/epoch
```

重复 patch 的扩散噪声、时间步和文本模板仍会变化。

### 6. 训练 3000 step

推荐先训练 3000 step：

```powershell
python main.py `
  --spatial_encoder_embedding `
  --base configs\latent-diffusion\txt2img-1p4B-finetune-encoder+embedding.yaml configs\latent-diffusion\anomalydiffusion-8gb.yaml `
  --actual_resume models\ldm\text2img-large\model.ckpt `
  --train True `
  --no-test True `
  --gpus "0," `
  --init_word anomaly `
  --mvtec_path .\data\mvtec `
  --low_vram `
  --native_patch_training `
  --run_dir_name anomaly-patch-checkpoints `
  --max_steps 3000
```

正常启动时应看到：

```text
train, Personalized_mvtec_encoder, 1460
```

训练结果：

```text
logs/anomaly-patch-checkpoints/checkpoints/
├── spatial_encoder.pt
├── embeddings.pt
├── embeddings_gs-3000.pt
└── last.ckpt
```

生成依赖的是 `spatial_encoder.pt` 和 `embeddings.pt`。检查：

```powershell
Test-Path .\logs\anomaly-patch-checkpoints\checkpoints\spatial_encoder.pt
Test-Path .\logs\anomaly-patch-checkpoints\checkpoints\embeddings.pt
```

两个命令都必须返回 `True`。如果 3000 step 效果仍不稳定，可将 `--max_steps` 改为 `6000`，并使用新的 `--run_dir_name` 做独立对照实验。

### 7. 改进二：mask 外结构相似度检索

生成时不再从 127 张正常图中完全随机选择目标，而是使用对应真实缺陷图作为结构参考，在所有正常图中检索。

检索流程：

1. 将参考缺陷图和正常图转为灰度并缩小到 `96×96`。
2. 分别标准化亮度和对比度，减少曝光差异影响。
3. 从比较区域中排除 defect mask。
4. 计算 mask 外归一化灰度差异。
5. 计算 mask 外 Sobel 边缘差异。
6. 合并为结构分数：

```text
结构分数 = 0.8 × 灰度结构差异 + 0.2 × Sobel 边缘差异
```

结构分数越低越相似。最终取分数最低的 3 张正常图，再随机选择一张：

```text
所有正常图 → mask 外结构打分 → Top-3 → 随机选择
```

这样既避免明显错误的随机配对，又保留一定生成多样性。

重要说明：检索只使用实际像素内容，不使用文件名含义、时间戳、`manifest.json` 中的分组或 `R0C0/R0C1/R1C0/R1C1` 等字段。

对应参数：

```text
--structure_match_top_k 3
```

### 8. 改进三：局部配准

结构检索完成后，对参考缺陷 patch 和选中的正常 patch 做小范围平移配准：

1. 在 mask 附近裁剪原生 `256×256` patch。
2. 将比较图缩小到 `128×128` 加速搜索。
3. 将 mask 及其膨胀邻域排除，防止真实缺陷干扰配准。
4. 搜索原图尺度 `±12` 像素内的平移。
5. 对大位移加入惩罚，避免重复 PCB 纹理产生周期性误匹配。
6. 只移动 mask，不旋转、缩放或扭曲正常图。

对应参数：

```text
--local_registration
```

局部配准的目的是修正小范围位置偏差，不承担跨版型匹配；跨图结构相似性由前一步检索负责。

### 9. 改进四：扩散生成与 Lab 颜色协调

配准后的正常 patch 和 mask 输入 3000-step AnomalyDiffusion 模型，执行 200 步 DDIM inpainting。

扩散输出可能存在整体色偏，因此在最终融合前执行 Lab 颜色协调：

1. 在 mask 外取宽度约 12 像素的环带。
2. 分别计算扩散图和目标正常图环带的 Lab 均值、标准差。
3. 将扩散图的 Lab 分布映射到目标正常图。
4. 将标准差缩放限制在 `[0.67, 1.5]`，防止过度调色。
5. 只使用 mask 外环带估计参数，不直接使用缺陷内部颜色。

这样可以修正生成 patch 的曝光和色调，同时尽量保留缺陷自身的对比度。

对应参数：

```text
--lab_color_match
```

### 10. 改进五：4 像素向内羽化与原图回贴

最终融合采用向 mask 内部逐级衰减的 alpha，而不是直接二值硬切换：

```text
mask 边缘：更多保留原图
mask 内部：逐渐增加生成缺陷权重
mask 外部：100% 保留原正常图
```

推荐参数：

```text
--feather_pixels 4
```

扩散完成后，根据训练和推理共用的裁剪框，将 patch 放回原始 `554×522` 正常图。当前验证结果中，mask 外变化像素数为 0。

第一轮不建议使用 `--adaptive_mask`。它会在扩散潜空间扩大生成范围，而最终输出仍按真实 mask 融合，可能重新引入边缘不一致。

### 11. 最终生成命令

先生成 10 张检查效果：

```powershell
python generate_with_mask.py `
  --data_root .\data\mvtec `
  --sample_name pcb `
  --anomaly_name GE2-C `
  --batch_size 1 `
  --num_samples 10 `
  --native_patch `
  --feather_pixels 4 `
  --checkpoint_dir .\logs\anomaly-patch-checkpoints\checkpoints `
  --structure_match_top_k 3 `
  --local_registration `
  --lab_color_match
```

确认质量后，将 `--num_samples` 改为 `100` 或 `500`。

超过 73 张时会重复使用 mask，但 Top-3 正常图选择和扩散噪声仍可产生不同结果。

### 12. 输出目录与文件说明

最终改进版输出位于：

```text
generated_dataset_matched/pcb/GE2-C/
├── image/          # 最终 554×522 合成缺陷图，PNG
├── mask/           # 对应 554×522 二值标签，PNG
├── ori/            # 被选中的原始正常图
├── raw-image/      # Lab 校正后、回贴前的扩散 patch
├── recon/          # VAE 重建 patch
├── image-mask/     # 合成图和 mask 对照图
└── metadata/       # 每张图的检索与配准信息
```

每个 `metadata/*.json` 包含：

```json
{
  "normal_source": "选中的正常图",
  "mask_source": "使用的 mask",
  "reference_defect": "结构检索参考缺陷图",
  "structure_match_score": 0.95,
  "registration_shift_xy": [12, 0],
  "registration_score": 0.68,
  "crop_box": [298, 0, 554, 256],
  "structure_match_top_k": 3,
  "lab_color_match": true,
  "feather_pixels": 4
}
```

这些信息用于追溯每张合成图的生成过程，而不是用于按照文件名进行分组。

### 13. 已完成的实验版本

| 版本 | 训练/生成策略 | 输出或权重目录 | 主要结论 |
|---|---|---|---|
| Baseline-1000 | 整图缩放 256、1000 step | `logs/anomaly-checkpoints` | 能跑通，但模糊且材质不稳定 |
| Native-Patch-3000 | 原生 patch、全部 73 张、3000 step | `logs/anomaly-patch-checkpoints` | 缺陷尺度和 PCB 清晰度明显改善 |
| Native generation | 原生 patch 回贴、mask 外保留 | `generated_dataset_native` | 输出恢复到 554×522，背景变化为 0 |
| Matched generation | Top-3 检索、局部配准、Lab、羽化 | `generated_dataset_matched` | 结构适配性优于完全随机正常图配对 |

最终流程已实测生成 10 张，耗时约 108 秒（包含一次基础模型加载），输出尺寸为 `554×522`，mask 外变化像素最大值为 0。

### 14. 推荐实验顺序

1. 检查数据数量和目录。
2. 检查基础 LDM checkpoint。
3. 训练 Native-Patch 3000-step 模型。
4. 检查 `spatial_encoder.pt` 和 `embeddings.pt`。
5. 使用最终命令生成 10 张。
6. 对比 `image/`、`ori/`、`mask/` 和 `metadata/`。
7. 人工剔除明显不真实的生成样本。
8. 确认质量后批量生成 100～500 张。
9. 使用相同训练配置做 6000-step 对照实验，而不是直接覆盖 3000-step 权重。
10. 在下游缺陷检测任务中比较真实少样本、Baseline 生成和改进版生成三组结果。

建议至少记录：

- 下游检测 AP、召回率和误报率；
- 每个生成版本的有效样本比例；
- mask 外像素变化；
- 真实图与生成图的 LPIPS/FID 或特征距离；
- 3000-step 与 6000-step 的真实感和过拟合差异。

### 15. 常见问题

#### 15.1 找不到 `spatial_encoder.pt`

错误：

```text
FileNotFoundError: ... spatial_encoder.pt
```

原因：新模型尚未训练完成，或 `--checkpoint_dir` 指向错误目录。先执行：

```powershell
Test-Path .\logs\anomaly-patch-checkpoints\checkpoints\spatial_encoder.pt
Test-Path .\logs\anomaly-patch-checkpoints\checkpoints\embeddings.pt
```

#### 15.2 终端出现 `pkg_resources`、Lightning 或 Hugging Face Warning

这些是依赖弃用警告，不是训练或生成失败。只要没有 traceback，DDIM 进度继续运行即可。

#### 15.3 推理时打印 `['sculpture']`

这是基础配置初始化 embedding manager 时的输出。随后会从 `embeddings.pt` 加载训练好的 anomaly embedding，本身不是错误。

#### 15.4 CUDA 显存不足

保持：

```text
--batch_size 1
--low_vram
precision: 16
```

关闭其他占用 GPU 的程序。不要直接将整图推理尺寸改成 512；原生 256 patch 更适合当前 8 GB 显存。

#### 15.5 缺陷仍然像白色块或污渍

结构检索、配准和 Lab 调色解决的是“缺陷与目标 PCB 的结构和颜色适配”，不能完全替代生成模型对缺陷材质的学习。如果缺陷形态仍不真实，优先尝试：

1. 对比 3000 和 6000 step；
2. 检查真实标注是否精确覆盖缺陷；
3. 对生成结果做人工质量过滤；
4. 增加真实缺陷 residual/copy-paste + Poisson 融合对照方案；
5. 后续尝试 U-Net LoRA 或工业图像 inpainting 模型，而不只是训练 embedding 与 spatial encoder。

### 16. 本项目涉及的主要文件

| 文件 | 作用 |
|---|---|
| `main.py` | 新增原生 patch 训练和独立实验目录参数 |
| `ldm/data/personalized.py` | 原生裁剪、全部数据、结构检索和局部配准 |
| `generate_with_mask.py` | checkpoint 选择、Lab 调色、羽化、原图回贴和 metadata |
| `configs/latent-diffusion/anomalydiffusion-8gb.yaml` | 8 GB 显存训练配置 |
| `scripts/prepare_pcb_mvtec.py` | 原始数据标准化和 polygon mask 生成 |
| `name-anomaly.txt` | 当前训练类别与缺陷名称 |

# PCB 异常生成：当前改动、训练与推理指南

本文记录截至 2026-07-14 当前工作区中，为 PCB 缺陷生成实验实施并保留的改动，以及复现实验所需的命令。当前推荐基线是：单一 PCB 数据集、学习率 `5e-4`、embedding 正则 `2e-6`、混合 mask 下采样、训练 1000 步、每次推理 20 张。

## 1. 当前保留的代码改动

### 1.1 修复 batch mask 的维度广播错误

文件：`ldm/models/diffusion/ddpm.py`

新增统一的 `mask_to_latent()`。mask 在进入 latent loss 和采样逻辑前统一转换为：

```text
[B, 1, H, W]
```

旧代码可能保留为 `[B,H,W]`。当 batch size 和 latent channel 都为 4 时，PyTorch 可能把 batch 维错误广播成 channel 维，导致不同样本的 mask 混入不同 latent 通道。当前实现同时处理 2D、3D、4D mask，并保证单通道。

### 1.2 逐连通域混合 mask 下采样策略

文件：`ldm/models/diffusion/ddpm.py`

mask 从图像分辨率缩放至 32×32 latent 时：

1. 默认保留原始双线性 resize 加 `0.5` 阈值的行为；
2. 对原始 mask 做 8 邻域连通域分析；
3. 如果某个连通域在 32×32 mask 中完全没有对应单元，只对这个连通域使用
   `adaptive_max_pool2d` 并补回；
4. 因此普通和大 mask 保持原双线性边界，也能处理“同一张图的大缺陷保留、
   小缺陷消失”的情况。

在 `data_act_50x_mvtec_exact` 的 473 个真实 mask 上检查时，逐连通域策略在
190 张图中补回了旧路径遗漏的连通域，共补回 491 个 latent 单元。

这不是全量 MaxPool。全量 MaxPool 会系统性扩大所有缺陷 mask，已经试验过但没有保留为当前策略。

### 1.3 mask 面积归一化扩散 loss

文件：`ldm/models/diffusion/ddpm.py`

当前噪声预测损失只在 mask 内计算，并按每个样本的有效 mask 面积和 latent 通道数归一化：

```python
masked_loss = elementwise_loss * mask
valid_elements = mask.sum(dim=(1, 2, 3)).clamp_min(1.0) * elementwise_loss.shape[1]
loss_simple = masked_loss.sum(dim=(1, 2, 3)) / valid_elements
```

这样每个样本按“mask 内平均误差”参与训练，避免小缺陷因整张 32×32 latent 画布求平均而被稀释，也避免大 mask 仅因面积更大就支配总 loss。

注意：面积归一化不能提高空间分辨率，也不能保证颜色和 PCB 纹理正确。非常小的缺陷在 32×32 latent 中仍可能只有一个单元；大缺陷则仍受冻结 U-Net 的生成能力限制。

### 1.4 embedding 正则改为逐元素 MSE

文件：`ldm/modules/embedding_manager2.py`

`embedding_to_coarse_loss()` 当前使用优化 embedding 与 coarse embedding 之间的逐元素均方误差，而不是可能发生正负抵消的聚合差值。当前推荐权重为：

```yaml
embedding_reg_weight: 2.0e-6
```

`0`、`2e-6`、`1e-4` 已做过对比；`1e-4` 未观察到收益，不再继续调该参数。

### 1.5 恢复原始逐步 inpainting latent 融合

固定/融合 latent 噪声的试验未提升质量，已经回退。当前采样仍使用项目原有逻辑：每个去噪时间步对原图重新加对应时间步的噪声，并在 mask 外恢复原图 latent。该试验不属于当前推荐配置。

### 1.6 单板数据的原生 256×256 patch

文件：`ldm/data/personalized.py`

当前训练与推理支持围绕缺陷 mask 裁剪原始分辨率的 256×256 patch：

- 训练配置使用 `native_patch: true`；
- 推理命令使用 `--native_patch`；
- 推理后将生成 patch 放回原始大图；
- 验证集使用固定、可复现的 64 个样本；
- 推理数据类支持独立 `mask_root`，并兼容两种 mask 根目录层级。

### 1.7 推理选项和结果记录

文件：`generate_with_mask.py`

当前增加或保留的主要选项：

- `--mask_root`：指定真实 mask 根目录；
- `--native_patch`：在缺陷附近生成 256×256 patch 并放回全图；
- `--full_precision`：关闭 CUDA FP16 autocast，使用全精度推理；
- 最终合成固定使用二值硬 mask：mask 内采用生成结果，mask 外恢复正常原图；
- `--lab_color_match`：可选 Lab 色彩协调，默认关闭；
- `--structure_match_top_k`：可选结构相似正常图检索，默认 0；
- `--local_registration`：可选局部平移配准，默认关闭；
- metadata 会记录正常图、mask、参考缺陷图、裁剪框和上述推理设置。

当前标准推理设置：Lab 色彩匹配关闭、二值 mask 硬合成，每次生成 20 张。

### 1.8 `data_act_50x` 的精确 MVTec 转换

文件：`scripts/prepare_pcb_mvtec.py`

转换脚本现在：

- 只读取合法图片后缀，忽略 `.downloading` 等临时文件；
- 支持 `--source_label`，允许源 JSON 标签 `ACT-C` 与输出目录名 `GE2-C` 不同；
- 使用 PIL `ImageDraw.polygon`，与原转换逻辑一致；
- 验证异常标注非空、标签正确、polygon 合法、生成 mask 非空；
- 输出 `manifest.json`，保存每个输出文件对应的原图和 JSON；
- 输出目录已存在时拒绝覆盖，避免误删或混合旧数据。

当前精确数据集：

```text
data_act_50x_mvtec_exact/pcb/train/good             113 张正常图
data_act_50x_mvtec_exact/pcb/test/GE2-C             473 张缺陷图
data_act_50x_mvtec_exact/pcb/ground_truth/GE2-C     473 张 mask
```

`scripts/prepare_act50x_mvtec.py` 是早期自定义转换尝试，不应再用于当前基线；当前应使用 `prepare_pcb_mvtec.py`。

## 2. 已完成的主要实验及结论

- 学习率 `5e-3`：出现 NaN、纯黑图或严重不稳定，不再使用。
- 学习率 `5e-4`：训练稳定，是当前基线。
- embedding 正则 `0` 对 `2e-6`：用于确认 embedding 漂移影响；当前保留 `2e-6`。
- embedding 正则 `1e-4`：未观察到提升，停止调节。
- 固定/融合 latent 噪声：未提升甚至略下降，已回退。
- 全量 MaxPool mask：总体提升不明显，不保留。
- 混合 MaxPool：只救回会消失的小 mask，当前保留。
- 临时关闭羽化、FP32 推理：未解决彩色异常，之后恢复默认推理。
- Lab 色彩匹配：当前关闭；它是推理后处理，不参与训练 loss。
- 单一 PCB 数据：当前训练运行名为 `singlepcb_act50x_exact_hybridmask_1k`。

## 3. 当前基线的实际参数

实验配置：`configs/experiments/singlepcb_act50x_hybridmask_1k.yaml`

```yaml
model:
  base_learning_rate: 5.0e-4
  params:
    embedding_reg_weight: 2.0e-6

lightning:
  modelcheckpoint:
    params:
      every_n_train_steps: 1000
  trainer:
    max_steps: 1000
```

其余合并后的关键参数：

```text
输入 patch                  256×256
latent                      4×32×32
batch size                  4
num_workers                 4
precision                   FP32（训练）
accumulate_grad_batches     1
训练 seed                   23
验证样本                    64
embedding vectors           8
embedding 学习率            5e-4
spatial encoder 学习率      1e-5（主学习率的 0.02）
U-Net                       冻结
VAE                         冻结
BERT                        冻结
实际训练部分                token embedding + spatial encoder
EMA                         关闭
```

训练 loss 为 mask 面积归一化扩散噪声预测 loss，加权重 `2e-6` 的 embedding MSE 正则。目前没有加入图像重建、感知、mask 边缘、Lab 色彩或 PCB 结构一致性 loss。

## 4. 自己训练时通常要改哪些地方

### 4.1 换数据集

先把源数据转换成 MVTec 层级。当前 `data_act_50x` 的命令是：

```bash
/home/user/anaconda3/envs/anomalydiffusion/bin/python scripts/prepare_pcb_mvtec.py \
  --source_root data_act_50x \
  --output_root data_act_50x_mvtec_exact \
  --category pcb \
  --anomaly GE2-C \
  --source_label ACT-C
```

如果换数据，修改：

- `--source_root`：原始数据根目录；
- `--output_root`：转换后数据根目录；
- `--category`：板材/类别目录名；
- `--anomaly`：模型使用的异常名和输出目录名；
- `--source_label`：JSON polygon 中的真实 label。

如果输出目录已经存在，脚本会停止。要重建时请先人工确认并改用一个新的 `--output_root`，不要直接覆盖旧数据。

### 4.2 改训练时长、学习率或正则

编辑：

```text
configs/experiments/singlepcb_act50x_hybridmask_1k.yaml
```

常改字段：

```yaml
model:
  base_learning_rate: 5.0e-4        # 当前不建议改回 5e-3
  params:
    embedding_reg_weight: 2.0e-6
lightning:
  trainer:
    max_steps: 1000                  # 可改为 3000 或 5000
```

命令行的 `--max_steps` 也应与配置一致。实验名必须换成新名字，避免与旧日志混淆。例如：

```text
singlepcb_act50x_exact_hybridmask_3k
```

### 4.3 换类别或只训练指定异常

当前配置 `use_all_anomalies: true`，会读取数据根目录中列出的异常组合。只有一个类别时没有歧义。如果以后同一根目录包含多个类别，建议在训练命令中显式增加：

```bash
--sample_name pcb --anomaly_name GE2-C
```

并检查 `main.py` 输出的最终数据参数，确保没有混入其他板材或异常类。

### 4.4 改推理设置

推理时最常改：

- `--checkpoint_dir`：对应训练运行的 checkpoint 目录；
- `--checkpoint_step`：要加载的训练步数；
- `--output_root`：独立结果目录；
- `--num_samples 20`：当前统一为 20；
- `--seed`：对比实验应保持一致；
- 最终合成固定为二值硬 mask，不再提供羽化参数；
- `--lab_color_match`：只有明确要开启时才添加；不写就是关闭；
- `--full_precision`：只有诊断 FP16 影响时才添加。

## 5. 单独执行训练的命令

以下命令只训练，不自动推理：

```bash
/home/user/anaconda3/envs/anomalydiffusion/bin/python main.py \
  --base \
    configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml \
    configs/latent-diffusion/anomalydiffusion-4090-native.yaml \
    configs/experiments/singlepcb_act50x_hybridmask_1k.yaml \
  --mvtec_path data_act_50x_mvtec_exact \
  --run_dir_name singlepcb_act50x_exact_hybridmask_1k \
  --seed 23 \
  --scale_lr False \
  --max_steps 1000 \
  --train True \
  --no-test True
```

训练结果保存在：

```text
logs/singlepcb_act50x_exact_hybridmask_1k/checkpoints/
```

主要文件：

```text
embeddings_gs-1000.pt
spatial_encoder_gs-1000.pt
last.ckpt
```

如果训练 3000 步，至少同步修改：

```text
配置中的 max_steps: 3000
命令中的 --max_steps 3000
实验名改为新的 3k 名称
checkpoint 保存频率按需要调整
```

## 6. 单独执行推理的命令

当前默认推理：20 张、Lab 色彩匹配关闭、二值 mask 硬合成、native patch：

```bash
/home/user/anaconda3/envs/anomalydiffusion/bin/python generate_with_mask.py \
  --data_root data_act_50x_mvtec_exact \
  --mask_root data_act_50x_mvtec_exact/pcb/ground_truth \
  --sample_name pcb \
  --anomaly_name GE2-C \
  --checkpoint_dir logs/singlepcb_act50x_exact_hybridmask_1k/checkpoints \
  --checkpoint_step 1000 \
  --output_root inference_singlepcb_act50x_exact_hybridmask_1k \
  --num_samples 20 \
  --batch_size 1 \
  --seed 42 \
  --native_patch
```

上述命令直接使用二值硬 mask 合成。不写 `--lab_color_match` 表示关闭 Lab
色彩匹配。旧羽化参数已经删除，继续传入会由参数解析器明确报错。

推理结果保存在：

```text
inference_singlepcb_act50x_exact_hybridmask_1k/pcb/GE2-C/
```

其中：

```text
image/       最终与正常原图按二值 mask 硬合成后的结果
raw-image/   模型生成的完整 256×256 patch，不代表最终合成图
image-mask/  最终图与 mask 的可视化
mask/        使用的 mask
ori/         正常输入图
recon/       VAE 重建结果
metadata/    每张结果的来源和推理设置
```

## 7. 一键执行数据准备、训练和推理

现有脚本：

```bash
bash scripts/run_singlepcb_act50x_1k.sh
```

它会依次：

1. 在数据不存在时进行转换；
2. 训练 1000 步；
3. 加载 step 1000 checkpoint 推理 20 张。

如果只想训练或只想推理，请使用前两节的分开命令，不要运行一键脚本。

## 8. 当前结果解释的注意事项

- 判断模型本身生成了什么，应看 `raw-image`；判断最终可用效果，应看 `image` 和 `image-mask`。
- 二值 mask 合成属于推理后处理，不参与训练；`--lab_color_match` 仍为可选后处理。
- 面积归一化只保证不同 mask 面积的样本按 mask 内平均误差训练，不会修复坏标注、提升 latent 分辨率或解冻 U-Net。
- 当前大缺陷的彩色/非 PCB 纹理可能同时来自源缺陷数据语义和冻结 U-Net 的通用生成先验；加入重建 loss 前应先审核大 mask 对应的原始缺陷图。
- 对比两个 checkpoint 时应固定数据、mask、`--seed`、样本数和所有推理选项。

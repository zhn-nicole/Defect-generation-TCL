# DefectFill 论文分析与本项目借鉴方案

本文档分析论文 **DefectFill: Realistic Defect Generation with Inpainting Diffusion Model for Visual Inspection**，并结合当前 AnomalyDiffusion 改造项目，给出可实施的借鉴顺序。

> 结论先行：不建议立即把现有模型整体替换为 DefectFill。当前项目已经实现了“DDIM 每一步保留掩码外背景”和“最终原图硬回贴”，近期最值得加入的是 **Low-Fidelity Selection（LFS，多候选自动筛选）**。随后再实验对象损失和注意力损失。切换到 Stable-Diffusion-2-Inpainting + LoRA 属于高成本的独立路线。

## 1. 论文与资料

- 本地论文：`Song_DefectFill_Realistic_Defect_Generation_with_Inpainting_Diffusion_Model_for_Visual_CVPR_2025_paper.pdf`
- 会议：CVPR 2025
- 官方页面：[CVF Open Access](https://openaccess.thecvf.com/content/CVPR2025/html/Song_DefectFill_Realistic_Defect_Generation_with_Inpainting_Diffusion_Model_for_Visual_CVPR_2025_paper.html)
- 论文及补充材料：[arXiv 2503.13985](https://arxiv.org/abs/2503.13985)

下文将“论文明确给出的设计”和“针对本项目的建议”分开描述，避免把建议参数误认为论文原始参数。

## 2. DefectFill 要解决的问题

论文认为，少样本缺陷生成必须同时解决三个问题：

1. 学到缺陷本身的局部纹理和细小结构，而不是把缺陷区域恢复成正常表面。
2. 学到缺陷与承载物体之间的语义关系，使颜色、材质和边界自然融合。
3. 让表示缺陷的文本 token 精确关注缺陷掩码，避免缺陷缺失、越界或只覆盖掩码的一部分。

DefectFill 的完整方案由三部分组成：

- 使用预训练的 Stable Diffusion Inpainting 网络，而不是普通文生图网络；
- 用缺陷损失、对象损失和注意力损失进行少样本微调；
- 推理时做背景 latent 约束，并从多个候选中自动选出缺陷表达更明显的结果。

## 3. 所用网络

### 3.1 基础模型

论文使用 **Stable-Diffusion-2-Inpainting**。整体仍是潜空间扩散模型，包含：

- VAE Encoder `E`：将图像 `I` 编码成潜变量 `x0`；
- VAE Decoder `D`：将潜变量还原成图像；
- 文本编码器：编码对象名和缺陷 token `[V*]`；
- Inpainting UNet：预测潜空间噪声；
- Cross-Attention：把文本条件注入 UNet，并提供 token 的空间注意力图。

普通 SD 的 UNet 通常接收 4 通道噪声 latent。SD2 Inpainting 额外接收背景 latent 和 mask：

```text
x_t_inpaint = concat(x_t, E(B), M)
```

其中 `x_t` 为 4 通道加噪 latent，`E(B)` 为 4 通道背景 latent，`M` 为 1 通道掩码，因此 Inpainting UNet 输入为 9 通道。这与当前项目的 4 通道 UNet 不是同一种权重接口。

### 3.2 微调范围

论文没有全量训练模型，而是：

- 用 LoRA 微调 UNet 的 attention projection；
- 用 LoRA 微调文本编码器 projection；
- LoRA rank 为 8，dropout 为 0.1，scaling factor 为 16；
- 缺陷占位 token 使用 `sks`。

这种方案比只训练 textual-inversion embedding 更有能力学习局部纹理与上下文融合。

## 4. 训练方法与损失

一张真实缺陷图 `I` 和对应二值掩码 `M` 会构成两条训练分支，两条分支共享同一次采样的时间步、噪声和加噪 latent。

### 4.1 缺陷损失 L_def

先把真实缺陷区域遮掉：

```text
B_def = (1 - M) * I
```

模型接收 `concat(x_t, E(B_def), M)`，提示为 `A photo of [V*]`。噪声预测误差只在真实缺陷掩码内计算：

```text
L_def = || M * (epsilon - epsilon_pred) ||²
```

作用：迫使模型学习真正的缺陷纹理，防止模型仅依据周围背景把遮挡区恢复成正常区域。

### 4.2 对象损失 L_obj

论文为每张图生成由 **30 个随机矩形**组成的 `M_rand`，让模型在整张图不同位置执行补全。随机矩形边长为图像尺寸的 3%～25%，提示为 `A [Object] with [V*]`。

训练误差仍强调真实缺陷区，但背景不完全丢弃：

```text
M' = M + alpha * (1 - M)
L_obj = || M' * (epsilon - epsilon_pred) ||²
```

论文设置 `alpha = 0.3`。`M_rand` 用于构造 inpainting 条件，损失权重 `M'` 仍由真实缺陷 mask `M` 决定。该分支同时学习对象上下文和缺陷与对象的关系，是改善颜色、纹理和语义融合的关键部分。

### 4.3 注意力损失 L_attn

论文提取对象分支中 `[V*]` token 的 cross-attention map：

- 只使用 UNet decoder 层；
- 将不同分辨率的 attention map 缩放到 latent 尺寸；
- 对各层中 `[V*]` 对应的 map 求平均；
- 与真实缺陷掩码计算 L2 误差。

```text
L_attn = || A_t^[V*] - M ||²
```

作用：让缺陷 token 的响应落在 mask 内，尤其有利于细小、细长或不规则缺陷。

### 4.4 总损失与论文参数

```text
L = 0.5 * L_def + 0.2 * L_obj + 0.05 * L_attn
```

| 参数 | DefectFill 原文设置 |
|---|---:|
| 基础模型 | Stable-Diffusion-2-Inpainting |
| batch size | 4 |
| 训练步数 | 2000 |
| warmup | 前 100 步线性 warmup |
| UNet LoRA 学习率 | 2e-4 |
| 文本编码器 LoRA 学习率 | 4e-5 |
| LoRA rank / dropout / scaling | 8 / 0.1 / 16 |
| `lambda_def` / `lambda_obj` / `lambda_attn` | 0.5 / 0.2 / 0.05 |
| 对象损失背景权重 `alpha` | 0.3 |
| 图像和 mask 增强 | 同步缩放 1.0～1.125 倍，再裁回原尺寸 |

这些是论文参数，不应直接覆盖当前项目的 `5e-4`、`2e-6` 和 `1500 steps`。两者训练的参数集合与网络结构不同，学习率不能直接横向替换。

## 5. 推理方法

### 5.1 掩码内生成、掩码外逐步保真

输入是一张正常图和期望生成缺陷的位置 mask。每个 DDIM 去噪步骤都会把正常图 latent 按当前时间步加噪，用生成中的 latent 保留 mask 内区域，用加噪后的正常图 latent 替换 mask 外区域，再执行当前去噪步骤。

这比只在最终 RGB 图上回贴背景更强，因为背景约束参与全部去噪步骤，可减少全图偏色和结构漂移。

### 5.2 Low-Fidelity Selection（LFS）

同一张正常图和同一个 mask 使用不同初始噪声生成 8 个候选。只在 mask 区域比较候选图和原正常图，论文使用 LPIPS：

- LPIPS 低：模型更像是在恢复原来的正常内容，缺陷可能不明显；
- LPIPS 高：与原正常区域差异更大，缺陷通常更明显；
- 从 8 个候选中选择 mask 内 LPIPS 最高的一个。

论文所谓“低保真”是相对原正常内容而言，并不是选择视觉质量最差的图。单纯最大化 LPIPS 也可能选中噪声或偏色结果，因此 PCB 实施时建议增加质量门控。

### 5.3 下游使用

论文为每个缺陷类别分别学习并生成 1000 张图，分类使用 ResNet-34，定位使用 UNet 和 focal loss。在 MVTec AD 上约用三分之一真实缺陷图训练生成模型、剩余三分之二做测试；在 VisA 上使用每个对象前 10 对异常图-mask。

## 6. 论文实验与边界

### 6.1 有效性

- 去掉 `L_def` 后，模型容易把缺陷区恢复成正常表面；
- 去掉 `L_obj` 后，缺陷与对象材质/语义不协调；
- 去掉 `L_attn` 后，缺陷容易不完整或与 mask 错位；
- LFS 使平均 KID 从 28.485 降到 25.947，IC-LPIPS 从 0.247 升到 0.250；
- 对小缺陷对象提升明显，例如 capsule 分类准确率从 66.67% 到 87.50%，pill 从 64.58% 到 97.53%。

### 6.2 局限

DefectFill 擅长局部缺陷，但论文明确指出它不擅长影响整个物体的结构性缺陷，例如错位、翻转、缺件与位置关系异常。Inpainting 更容易学习 mask 内“长什么样”，不一定能理解全局几何关系“哪里错了”。

这与当前项目观察一致：大缺陷生成容易出现颜色和纹理异常，而真实测试中大缺陷本身又较容易识别。因此大缺陷不应成为主要合成目标。

## 7. 与当前项目的实现对照

| 能力 | DefectFill | 当前项目 | 判断 |
|---|---|---|---|
| 基础 UNet | SD2-Inpainting，9 通道输入 | 文生图 LDM，`in_channels: 4` | 结构不同，不能直接复用 UNet 权重 |
| 空间条件 | `x_t + background latent + mask` 拼接 | `masked_image` 送入 spatial encoder | 思路相似，注入路径不同 |
| 缺陷 token | `sks/[V*]`，文本与 UNet attention LoRA | `*`/异常 embedding + spatial encoder | 当前更接近 AnomalyDiffusion textual inversion |
| 缺陷区域噪声损失 | `L_def` | `ddpm.py` 已将预测和 target 乘 mask | 已有近似核心能力 |
| 小缺陷 mask 保留 | 未强调特定下采样方式 | `hybrid_maxpool` | 当前已有小缺陷增强 |
| 对象上下文损失 | 30 个随机框 + 背景权重 0.3 | 无等价双分支损失 | 值得实验 |
| token-attention 对齐 | decoder cross-attention 对齐 mask | 无等价训练损失 | 值得实验，但改动较深 |
| 每步背景 latent 回灌 | 有 | `ldm/models/diffusion/ddim.py` 第 146～170 行已有 | 不需重复实现 |
| 最终 RGB 背景回贴 | 重点是逐步 latent 约束 | `generate_with_mask_2.py` 第 356～360 行已有 | 当前多一层保险 |
| LFS 多候选筛选 | 8 候选，mask 内 LPIPS 最大 | 当前没有 | 最高优先级 |
| 尺寸配比 | 未给 small/medium/large 配比 | 当前推理 65%/25%/10% | 当前策略更适合 PCB |
| mask 与正常图匹配 | 未使用 Hungarian | 当前 mask-guided Hungarian | 应保留，和 LFS 互补 |

### 7.1 当前训练参数，不要与论文混淆

`configs/latent-diffusion/anomalydiffusion-4090-abcd1800.yaml` 当前设置：

```yaml
base_learning_rate: 5.0e-4
embedding_reg_weight: 2.0e-6
mask_downsample_mode: hybrid_maxpool
spatial_condition_mode: masked_image
batch_size: 4
max_steps: 1500
```

在 `--scale_lr False` 时，embedding 实际学习率是 `5e-4`。`--spatial_encoder_embedding` 路径下 spatial encoder 使用 `lr * 0.02`，即 `1e-5`。若启用 `--scale_lr True`，`main.py` 会按 GPU 数、batch size 和梯度累积倍数缩放，实际值会不同。

## 8. 建议的借鉴顺序

### P0：先做推理侧 LFS（优先推荐）

不改变训练权重，在 `generate_with_mask_2.py` 中为一个匹配结果生成 `K` 个不同 seed 的候选，再自动选一个：

| 缺陷级别 | 建议候选数 | 原因 |
|---|---:|---|
| small | 8 | 最容易被恢复成正常纹理，筛选收益最大 |
| medium | 4 | 平衡质量与成本 |
| large | 1～2 | 只维持分布，避免放大大缺陷伪影 |

PCB 版评分建议：

```text
score = masked_LPIPS
        - beta * boundary_ring_difference
        - gamma * color_outlier_penalty
```

- `masked_LPIPS` 防止生成正常内容；
- `boundary_ring_difference` 限制接缝和背景污染；
- `color_outlier_penalty` 只作候选拒绝门，不恢复以前的 LAB 颜色融合；
- 保留当前二值硬回贴，不重新引入羽化、top-k 或 LAB 融合。

建议新增参数：

```text
--lfs_candidates_small 8
--lfs_candidates_medium 4
--lfs_candidates_large 1
--lfs_metric lpips
--lfs_boundary_width 8
--lfs_boundary_weight 0.2
--lfs_reject_outliers True
```

LPIPS 需要先确认当前环境是否已有可用实现。若没有，可先用现有感知网络特征距离做实验版，不应为了筛选器破坏当前环境。

### P1：加入简化对象损失

保持当前 4 通道模型和 spatial encoder，先做兼容版：

1. 保留现有 mask 内噪声损失作为 `L_def_current`；
2. 同一 batch 构造 30 个随机框形成对象补全分支；
3. 对真实缺陷区权重设 1、背景设 0.3；
4. 初始可沿用论文 `0.5/0.2`，但必须在 PCB 验证集调参；
5. 关注边界环带颜色差和分尺寸 AP，而不只看总 loss。

预计修改点：

- `ldm/data/personalized.py`：同步构造随机框条件；
- `ldm/models/diffusion/ddpm.py`：增加双分支 forward 与 `L_obj`；
- 训练配置：增加损失权重和开关。

风险：当前 spatial encoder 条件与论文 9 通道 inpainting 条件不等价，对象损失会增加显存和每步耗时，必须用开关保留回退能力。

### P2：加入 decoder attention-mask 对齐

在 UNet decoder 的 cross-attention 模块暴露 `[V*]` attention map，统一缩放后与 `hybrid_maxpool` 保留下来的 latent mask 对齐。建议分别记录 `loss_def_current`、`loss_obj`、`loss_attn` 以及 attention 在 mask 内外的平均响应。

预计修改点：

- `ldm/modules/attention.py` 或实际 cross-attention 实现；
- `ldm/modules/diffusionmodules/openaimodel.py`；
- `ldm/models/diffusion/ddpm.py`。

该阶段对小缺陷有潜力，但比 LFS 和对象损失更容易出现 token 索引、分辨率对齐和显存问题。

### P3：独立实验完整 DefectFill 架构

若 P0～P2 仍不能解决颜色和纹理问题，再建立独立路线：

- 基础权重改为 Stable-Diffusion-2-Inpainting；
- UNet 输入由 4 通道改为 9 通道；
- 引入 LoRA 和论文三损失；
- 推理改为标准 inpainting conditioning；
- 保留本项目 Hungarian、尺寸配比、native patch 和最终回贴。

这不能通过简单修改一个 YAML 完成；现有 AnomalyDiffusion checkpoint、spatial encoder 和 embedding 权重也不能直接当作 SD2-Inpainting LoRA 使用。应采用新配置、新 checkpoint 目录和新推理入口，避免破坏现有链路。

## 9. 针对当前 PCB 数据的推荐方案

现阶段保持 `small=65%`、`medium=25%`、`large=10%`：

- small：真实训练 mask + `hybrid_maxpool` + LFS 8 候选，作为主要增强来源；
- medium：LFS 4 候选，增加边界一致性门控；
- large：优先真实缺陷，只少量生成；mask 超出 256 patch 安全范围时跳过或单独走更大 patch；
- LFS 不改变最终 65/25/10 数量配比，只在每个尺寸桶内部选优；
- Hungarian 负责“把 mask 放到合适正常图”，LFS 负责“从同一匹配的随机结果中选优”，两者应同时保留。

## 10. 验证和消融实验

固定同一组正常图、mask、随机种子池和生成数量，依次比较：

1. 当前基线；
2. 基线 + LFS；
3. 基线 + LFS + 简化 `L_obj`；
4. 基线 + LFS + `L_obj` + `L_attn`；
5. 如有必要，再比较完整 SD2-Inpainting 路线。

每组按 small、medium、large 单独统计：

- mask 内缺陷可见度或 masked LPIPS；
- mask 外背景误差；
- mask 边界环带颜色/纹理突变；
- 生成失败率和人工合格率；
- 下游检测/分割 AP、Recall、F1；
- 生成耗时和显存占用。

最终应以真实测试集下游指标为主，而不是只凭 LPIPS、KID 或肉眼质量。重点确认合成数据能否提高 small 缺陷召回，同时不降低正常样本准确率。

## 11. 最终建议

1. **立即可做：** 在 `generate_with_mask_2.py` 加入尺寸感知 LFS 和候选质量门控。
2. **不重复做：** 当前 DDIM 已逐步回灌掩码外背景，保存前也已硬回贴原图。
3. **下一轮训练：** 加简化对象损失，验证偏色和边界纹理是否改善。
4. **再下一轮：** 加 decoder cross-attention 与 mask 对齐，重点看 small 缺陷完整度。
5. **暂不建议：** 直接整体迁移到 SD2-Inpainting；这是新模型路线，不是普通小改动。
6. **数据策略：** small/medium/large 保持约 65/25/10，大缺陷以真实数据为主。

这个顺序能够先获得 DefectFill 最低风险、最直接的质量收益，同时保留当前项目已有的 Hungarian 匹配、小缺陷 mask 保留、尺寸配比和训练权重。

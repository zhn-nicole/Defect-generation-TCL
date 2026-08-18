# PCB 相对颜色损失实验与回退说明

> 当前状态：实验未被当前基线采用。实现以默认权重0的归档功能保留，历史配置移动到`configs/experiments/archive/`；详见`README_COLOR_LOSS_RECOVERY_ZH.md`。

## 实验目标

验证相对颜色损失能否让生成的 GE2-C 缺陷继承当前 PCB 的色彩体系，同时保留真实缺陷相对于其原始 PCB 上下文的颜色差异。该损失不要求缺陷匹配正常背景颜色。

## 2026-07-15 的代码变化

1. `ldm/models/diffusion/ddpm.py`
   - 新增`torch.nn.functional as F`导入，用于mask缩放和上下文环膨胀。
   - 为 `DDPM.__init__` 增加四个默认关闭的参数：
     - `relative_color_ab_weight=0.`
     - `relative_color_l_weight=0.`
     - `relative_color_max_t=399`
     - `relative_color_context_pixels=12`
   - 在 `LatentDiffusion.p_losses` 中保留 256×256 图像 mask。
   - 当颜色损失权重大于0且`t <= relative_color_max_t`时：
     - 从预测噪声反推预测`x0`；
     - 用冻结的VAE可微解码预测`x0`；
     - 解码真实`x0`作为监督目标；
     - 使用mask内部作为缺陷区，mask向外扩张12像素形成上下文环；
     - 在Lab空间计算“缺陷均值－上下文均值”；
     - 约束预测相对色差接近真实相对色差；
     - 对预测上下文均值停止梯度，避免通过改变背景降低损失；
     - Lab通道分别按100/128/128归一化；
     - 记录L、ab原始损失、加权颜色损失和启用样本比例。
   - VAE解码顺序为先解码无梯度真实目标、再解码需要反传的预测结果，避免batch内4个样本同时启用颜色损失时的显存峰值。
2. 曾新增实验配置：`configs/experiments/pcb_mvtecv2_relativecolor_1k.yaml`，最终已删除。
3. 曾新增训练推理脚本：`scripts/run_relativecolor_1k_and_infer20.sh`，最终已删除。
   - 脚本将固定配置名与运行目录名分开，当前运行目录使用`v2`，配置仍复用同一个消融yaml。

## 本次固定配置

- 数据：`data/mvtec_v2`大数据集。
- 训练步数：1000。
- 基础学习率：`5e-4`，未修改，也未加入warmup。
- U-Net和VAE保持冻结。
- 显存配置：`batch_size=2`、`accumulate_grad_batches=2`，有效batch仍为4；学习率和每个优化步的样本数不变。
- embedding正则：`2e-6`。
- 相对颜色权重：Lab ab为`0.02`，Lab L为`0.005`。
- 仅`t <= 399`启用颜色损失。
- 上下文环宽度：12像素。
- 推理：TopK=0、placement关闭、seed42、DDIM200、eta0、FP32、自适应羽化4像素。

## 为什么不会主动把缺陷抹成背景

目标不是让预测缺陷色等于PCB背景，而是匹配真实缺陷的相对色差：

```text
预测缺陷均值 - 预测上下文均值
    对齐
真实缺陷均值 - 真实上下文均值
```

当真实缺陷与背景存在颜色差时，生成缺陷完全等于背景会得到非零损失。

## 兼容性与回退

默认配置中的两个颜色权重均为0，因此旧配置和旧checkpoint不启用新损失，原有训练行为保持不变。

最小回退方法：不要合并`configs/experiments/pcb_mvtecv2_relativecolor_1k.yaml`，或者显式设置：

```yaml
model:
  params:
    relative_color_ab_weight: 0.0
    relative_color_l_weight: 0.0
```

完全代码回退时，在`ldm/models/diffusion/ddpm.py`删除本README“代码变化”第1项列出的构造参数、成员变量和`p_losses`相对颜色代码块，并删除两个新增实验文件即可。旧训练产物和旧推理目录不需要删除。

## 实验产物

- 首次正式运行在第7步因旧解码顺序的瞬时显存峰值停止，失败目录保留为`logs/pcb_mvtecv2_relativecolor_1k`，没有产生1000步checkpoint。
- 第二次正式运行调整了解码顺序，但batch4最坏情况下仍在第12步达到24GB上限，失败目录保留为`logs/pcb_mvtecv2_relativecolor_1k_v2`。
- 有效训练目录：`logs/pcb_mvtecv2_relativecolor_1k_v3`
- 有效推理目录：`inference_pcb_mvtecv2_relativecolor_1k_v3_simple_fp32`

## 完成状态与实际记录

- v3已完成1000个优化步并成功退出训练。
- 已保存`embeddings_gs-1000.pt`与`spatial_encoder_gs-1000.pt`，同时保留343和686步中间权重。
- 训练末轮汇总：`loss_simple_epoch=0.22813`，加权相对颜色损失`loss_relative_color_epoch=0.0005717`，启用比例`0.39968`。
- 固定推理配置已完成20张；`image/raw-image/recon/mask/image-mask/metadata/ori`各20个文件。
- metadata确认TopK=0、placement关闭、shuffle关闭、DDIM200、eta0、Lab推理调色关闭、自适应羽化4像素。
- 与无相对颜色损失基线的同编号最终图哈希不同，说明新权重确实改变了输出，而不是复用了旧文件。

## 大数据集结论与回退决定

- 与`bbest`和无颜色损失`simple_fp32`完整20张局部对比后，大数据集v3没有稳定提升，编号10和14出现更突兀的缺陷颜色。
- 因此大数据集v3被判定为未采用；当前GE2-C候选配置回退到相对颜色权重为0的原基线。
- 在完成ACT50消融后曾完整回退；现按复现实验需求恢复为默认权重0的休眠分支，当前基线仍不启用。

## ACT50独立消融

- 历史配置：`configs/experiments/singlepcb_act50x_relativecolor_1k_val5.yaml`，最终已删除。
- 历史脚本：`scripts/run_act50x_relativecolor_1k_and_infer20.sh`，最终已删除。
- 数据：`data_act_50x_mvtec_exact`，只用于验证单产品颜色分布下该损失是否更有效。
- 学习率仍为`5e-4`，1000优化步，有效batch4，验证频率为每5轮。
- 训练目录：`logs/singlepcb_act50x_relativecolor_1k_val5`。
- 推理目录：`inference_singlepcb_act50x_relativecolor_1k_val5_simple_fp32`。

## ACT50结论与最终代码回退

- ACT50已完成1000步训练和20张推理。
- 与无颜色损失ACT50结果对比，编号8、9、10、11、16、17、18、19出现更明显的大块异物或贴图式伪影，没有改善小缺陷消失问题。
- 单产品数据没有使该损失有效，反而因数据量小更容易放大过拟合。
- 相对颜色构造参数、成员变量、可微VAE解码损失块和`F`导入现已作为默认关闭的归档功能恢复。
- 两套运行脚本不再保留；两套历史yaml移动到`configs/experiments/archive/`。
- 训练日志、checkpoint、推理结果和本文档保留，便于复盘；它们不会被当前基线加载。
- 当前代码恢复为实验前的mask归一化扩散损失与embedding正则损失。

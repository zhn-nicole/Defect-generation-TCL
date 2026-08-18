# 相对颜色损失：保留、启用与撤销

## 当前状态

相对颜色损失的实现保留在`ldm/models/diffusion/ddpm.py`中，但默认关闭。当前基础配置和warmup配置都没有设置颜色损失权重，因此不会执行Lab转换、VAE可微解码或颜色辅助损失，也不会增加训练显存和耗时。

默认值：

```yaml
relative_color_ab_weight: 0.0
relative_color_l_weight: 0.0
relative_color_max_t: 399
relative_color_context_pixels: 12
```

只要前两个权重保持0，训练行为就是无颜色损失基线。

## 历史实验结论

- 大数据集1000步：没有稳定超过`bbest`或无颜色损失基线，部分缺陷颜色更突兀。
- ACT50 1000步：缺陷更醒目，但多个样本出现大块异物和贴图式伪影；可能提高生成图自身的可检测性，但真实性和真实域泛化存在风险。
- 因此当前不启用，仅保留用于复现或未来配合显式PCB颜色条件继续研究。

完整过程见`README_RELATIVE_COLOR_EXPERIMENT_ZH.md`。

## 如何恢复历史实验

大数据集配置：

```text
configs/experiments/archive/pcb_mvtecv2_relativecolor_1k.yaml
```

ACT50配置：

```text
configs/experiments/archive/singlepcb_act50x_relativecolor_1k_val5.yaml
```

运行时把对应archive yaml追加到`main.py --base`配置列表末尾即可。archive目录表示这些配置不是当前推荐配置。

## 如何临时关闭

不要合并archive yaml，或者在最后一个配置中显式覆盖：

```yaml
model:
  params:
    relative_color_ab_weight: 0.0
    relative_color_l_weight: 0.0
```

## 如何从代码完全撤销

在`ldm/models/diffusion/ddpm.py`中删除：

1. `torch.nn.functional as F`导入；
2. 四个`relative_color_*`构造参数；
3. 四个对应成员变量；
4. `p_losses`开头的`image_mask = mask`；
5. 从`relative_color_enabled = ...`开始、到颜色损失日志记录结束的整个可选代码块。

随后删除`configs/experiments/archive/`中的两个relativecolor yaml。完全撤销不会影响已有checkpoint；推理本身不使用该训练损失。

## 依赖与显存

- 只有权重大于0时才在分支内部导入`kornia.color`。
- 启用后需要可微VAE解码，RTX 4090上应使用`batch_size=2`和`accumulate_grad_batches=2`保持有效batch4。
- 权重为0时不会执行上述额外计算。

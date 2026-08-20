# 3000步 Warmup + Hold + Cosine 多Checkpoint实验

## 固定条件

- 数据：`data/mvtec_v2`，训练集约1369张，与未来约1500张数据规模接近。
- U-Net与VAE冻结，只训练embedding和spatial encoder。
- batch size 4，峰值学习率`5e-4`，spatial encoder保持0.02倍。
- TopK、placement、shuffle和Lab推理调色关闭；FP32推理、DDIM200、eta0、自适应羽化4像素。
- 颜色损失默认权重0，不启用。

## 学习率曲线

```text
0-100步       0.1倍 -> 1.0倍线性warmup
100-1500步    保持1.0倍峰值
1500-3000步   cosine decay到0.2倍
```

embedding关键学习率：

```text
step 0       5e-5
step 100     5e-4
step 1500    5e-4
step 2000    4e-4
step 2500    2e-4
step 3000    1e-4
```

## 多Checkpoint

计划保存并推理：`500、1000、1500、2000、2500、3000`。每组输出20张同顺序GE2-C，便于严格比较最佳步数。

- 配置：`configs/experiments/pcb_mvtecv2_warmup_hold_cosine_3k.yaml`
- 脚本：`scripts/run_mvtecv2_warmup_hold_cosine_3k_multi.sh`
- 有效训练目录：`logs/pcb_mvtecv2_warmup_hold_cosine_3k_v2`
- 推理目录格式：`inference_pcb_mvtecv2_warmup_hold_cosine_3k_v2_gsSTEP_simple_fp32`

## 实验结果（已完成）

- 训练成功到达3000步，U-Net和VAE全程冻结，颜色损失未启用。
- `500、1000、1500、2000、2500、3000`六个checkpoint均已保存。
- 六组均用相同seed、相同20个输入、相同DDIM与后处理参数完成推理；每组包含20张`image`、`raw-image`、`recon`、`mask`、`image-mask`和`ori`。
- 观察缺陷区域的同编号放大对比，500到1500步的缺陷普遍较弱；2000步后缺陷可见度提升。2500步在缺陷清晰度和伪纹理风险之间是当前较好的折中，3000步没有显示出稳定的额外收益。

当前建议：先将`gs2500`作为候选最优checkpoint，将`gs2000`作为更保守的备选；最终选择应再用分割模型指标和更大样本量确认，不能只依据这20张肉眼结果。

## 验证频率

正式v2设置`check_val_every_n_epoch=100`，3000步内不触发训练中DDIM验证，避免验证采样改变随机状态。checkpoint仍按500个训练优化步保存，训练结束后统一做六组固定推理。

首次运行目录`logs/pcb_mvtecv2_warmup_hold_cosine_3k`在约980步、进入第3轮验证时发生PyTorch模块访问异常并停止；500步权重及异常时保存的980步现场保留，但不作为有效多checkpoint实验。v2从头训练，避免混入重置的优化器或scheduler状态。

## 回退

旧配置未设置`scheduler_config`时行为不变。完全回退时删除`ldm/lr_scheduler.py`中的`LambdaWarmUpHoldCosineScheduler`以及本实验yaml、脚本；已有训练和推理产物无需删除。

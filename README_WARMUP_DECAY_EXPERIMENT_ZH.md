# PCB Warmup + Decay 实验记录与回退

## 目标

在不改变峰值学习率、数据、模型冻结范围和推理策略的情况下，为1000步大数据集训练加入线性warmup与余弦衰减。

## 调度曲线

- embedding峰值学习率：`5e-4`。
- spatial encoder学习率：始终是embedding的`0.02`倍。
- 第0步倍率：`0.1`，embedding为`5e-5`。
- 第0至100步：线性warmup到倍率`1.0`。
- 第100至1000步：cosine decay到倍率`0.1`。
- 第1000步embedding约`5e-5`，spatial encoder约`1e-6`。

## 代码变化

- `ldm/models/diffusion/ddpm.py`的`configure_optimizers`增加统一的可选scheduler包装。
- 修复spatial encoder+embedding和spatial encoder分支提前返回、导致已有`scheduler_config`不生效的问题。
- 未配置`scheduler_config`时仍直接返回原优化器，旧配置行为不变。
- 新增配置：`configs/experiments/pcb_mvtecv2_warmup_cosine_1k.yaml`。
- 新增脚本：`scripts/run_mvtecv2_warmup_cosine_1k_and_infer20.sh`。

## 固定实验条件

- 数据：`data/mvtec_v2`。
- 1000个优化步，batch size 4，学习率不缩放。
- U-Net与VAE冻结，只训练embedding与spatial encoder。
- embedding正则`2e-6`。
- 推理：TopK=0、placement关闭、shuffle关闭、seed42、DDIM200、eta0、FP32、自适应羽化4像素。
- 训练目录：`logs/pcb_mvtecv2_warmup_cosine_1k`。
- 推理目录：`inference_pcb_mvtecv2_warmup_cosine_1k_simple_fp32`。

## 回退

最小回退：训练时不合并`pcb_mvtecv2_warmup_cosine_1k.yaml`，旧配置不会启用scheduler。

完全代码回退：删除`configure_optimizers`中的`with_optional_scheduler`局部函数，并把三个返回位置恢复为直接返回`opt`；随后删除本实验yaml和运行脚本。已有checkpoint与推理结果无需删除。

## 完成状态

- 2步烟雾训练确认Lightning逐优化步更新scheduler：第0步`lr_abs=5e-5`，第1步`5.45e-5`。
- 正式训练已完成1000步并保存343、686、1000步成对checkpoint。
- 日志实测第99步`4.955e-4`，第999步`5.00014e-5`，与设计曲线一致。
- 末轮`train/loss_simple_epoch=0.23402`，未出现NaN、显存溢出或调度重置。
- 固定推理已完成20张；`image/raw-image/recon/mask/image-mask/metadata/ori`各20个文件。
- metadata确认TopK=0、placement关闭、shuffle关闭、DDIM200、eta0、Lab推理调色关闭、自适应羽化4像素。

# RGB ControlNet 实验记录

## 实验目标

在保留已有 EA、ES 和 Attention-LoRA 缺陷知识的前提下，增加一条显式 RGB
上下文分支，使 Mask 内生成结果匹配当前 PCB 的局部颜色、走线和周期结构。

本实验不需要正常—异常配对图。训练条件来自异常图的 Mask 外正常区域；Mask
内真实缺陷被环带平均颜色替换，避免目标泄漏。推理时用相同方法处理正常图。

## 2026-07-29 第一版实现

### 初始化与冻结

- 初始化目录：
  `logs/first_test_abcd_small_attention_lora_r4_continue_1297_to_1500/checkpoints`
- 使用保留的最终 `embeddings.pt`、`spatial_encoder.pt` 和
  `attention_lora.pt`。目录中没有步数后缀文件，因此加载器会在请求1500步时
  明确回退到这三个最终文件。
- EA、ES、Attention-LoRA、主 UNet、VAE 和文本编码器全部冻结。
- 只优化 RGB Control 编码器及其 zero-conv。
- 新实验checkpoint只保存ControlNet；EA/ES/LoRA继续从原目录读取，避免每500步
  重复写入约1.4GB的冻结ES。

### 条件构造

异常训练图记为 `I_a`，二值缺陷区域记为 `M`。先取 Mask 外12像素环带的
RGB均值 `mean_ring`，构造：

```text
I_control = I_a * (1 - M) + mean_ring * M
```

`I_control` 经过冻结VAE得到4通道latent，二值Mask以最近邻方式缩放到latent
尺寸，二者拼成5通道：

```text
control_cond = concat(z_control, M_latent)
```

训练和推理使用完全相同的条件构造；训练时 Mask 外来自异常图中的正常PCB，
推理时来自待处理正常图。

### Control分支与注入

- 轻量卷积编码器产生32、16、8、4四个latent尺度的特征。
- Control内部通道为64、128、256、256，再由zero-conv投影到主UNet通道，
  不复制完整UNet。
- middle block和全部decoder/output blocks采用zero-conv残差注入。
- 注入只作用于Mask及其latent尺度一像素膨胀区域。
- 细到粗尺度强度为 `[1.0, 0.75, 0.5, 0.25]`。
- zero-conv以零初始化，因此训练第0步与旧模型输出一致。
- 第一版只使用原有Mask面积归一化扩散噪声损失，不加入RGB L1和边界损失，
  先单独验证RGB条件分支是否有效。

### 自适应patch

复用现有Mask包围盒逻辑：

```text
bbox最长边 <= 16  -> 原图裁64x64
bbox最长边 <= 48  -> 原图裁128x128
其余              -> 原图裁256x256
```

物理裁剪后统一缩放到256x256，VAE latent仍为32x32。

### 新增和修改文件

- `ldm/modules/diffusionmodules/openaimodel.py`
  - 新增 `LatentRGBControlEncoder`
  - UNet新增多尺度zero-conv decoder/middle残差注入
- `ldm/models/diffusion/ddpm.py`
  - 构造挖洞RGB latent条件
  - 新增ControlNet冻结、优化、加载和独立保存逻辑
  - 训练及DDIM推理传递 `control_cond`
- `main.py`
  - 新增 `--rgb_control_training`
- `generate_with_mask.py`
  - 新增 `--rgb_controlnet`
- `configs/experiments/abcd_rgb_controlnet_latent_1500.yaml`
- `scripts/run_abcd_rgb_controlnet_latent_1500_and_infer20.sh`

### 训练计划

- 总步数：1500
- checkpoint：500、1000、1500
- ControlNet学习率：`1e-4`
- batch size：4
- AMP精度：16
- 推理：固定seed 42，20张，DDIM 200步，FP32

### 运行结果

- FP16冒烟测试通过：仅4,939,520个参数可训练，首步损失正常。
- 正式首段在累计step 395发生旧工程曾出现过的Python/PyTorch模块对象运行时
  异常；不是CUDA OOM，Control权重已安全保存为
  `logs/abcd_rgb_controlnet_latent_1500/checkpoints/rgb_controlnet_gs-395.pt`。
- 新增续训配置
  `configs/experiments/abcd_rgb_controlnet_continue_395_to_1500.yaml`，从395训练
  剩余1105步。续训禁用ImageLogger的逐验证batch 200步DDIM采样，只保留数值
  验证，减少无关调用和约每epoch100秒开销。
- 续训成功完成，最终累计step为1500：
  `logs/abcd_rgb_controlnet_continue_395_to_1500/checkpoints/rgb_controlnet_gs-1500.pt`
  （约19MB）。
- 最后一个epoch的平均 `train/loss_simple` 为约0.158；训练过程无NaN和OOM。
- 20张固定推理完成，用时约2分38秒，输出目录：
  `inference_abcd_rgb_controlnet_latent_1500_global20_feather2_fp32`。
- `image`、`raw-image`、`mask`、`image-mask`、`ori`、`recon` 和 `metadata`
  七个目录均各有20个文件。
- 初步肉眼抽查：缺陷局限在Mask内，背景完整保留；样例0的棕/铜色缺陷和样例10
  的灰色小缺陷与附近PCB颜色的衔接较旧马赛克现象自然。但这只是20张定性检查，
  尚不能证明下游分割指标提升；下一步应与相同20张旧基线做逐编号放大对照。

## 2026-07-29 第二轮：Mask内颜色/材质约束

### 本轮目的

第一版已经明显增强局部性并减少大面积马赛克，但部分结果仍有块状异物和贴纸
感。本轮暂不改变ControlNet容量、注入层和EA/ES/LoRA权重，只为ControlNet增加
一个保守的Mask内颜色/材质目标。

### 新增损失

在低噪声时间步，从UNet预测噪声反推干净latent：

```text
pred_x0 = (x_t - sqrt(1-alpha_bar_t) * pred_eps) / sqrt(alpha_bar_t)
```

`pred_x0`通过冻结VAE Decoder得到预测RGB图。目标不是未经VAE的原始图，而是
训练缺陷latent `x_start`的VAE解码图，因此不会强迫ControlNet拟合VAE本身无法
表达的像素细节。两者只在二值Mask内部计算面积归一化Charbonnier损失：

```text
rho(d) = sqrt(d^2 + epsilon^2)
L_rgb = sum(M * rho(pred_rgb - target_rgb)) / (3 * sum(M))
L = L_diffusion + lambda_rgb * L_rgb
```

配置如下：

- 从累计1500步Controller继续到1900步，共400步。
- 1500至1549步仍只有扩散损失。
- 累计1550步开始启用RGB损失，100步内将权重从0线性增加至0.03。
- 只对`t <= 399`的batch样本启用。
- 每4个训练step解码一次，控制显存和时间开销。
- Charbonnier `epsilon=1e-3`。
- 暂不加入边界环损失，也暂不加入Control dropout。
- EA、ES、Attention-LoRA、主UNet、VAE和文本编码器继续冻结，只更新ControlNet。

### 文件变更

- `ldm/models/diffusion/ddpm.py`
  - 新增默认关闭的`rgb_reconstruction_*`配置。
  - 新增低噪声、低频率、Mask面积归一化的解码RGB Charbonnier损失。
- `configs/experiments/abcd_rgb_controlnet_color_1500_to_1900.yaml`
  - 本轮续训参数；`training_step_offset=1500`，训练400步。
- `generate_with_mask(2).py`
  - 按用户指定继续使用该推理文件。
  - 仅补充加载独立RGB ControlNet所需的两个参数和固定随机种子调用。
  - 保留该文件原有的小缺陷筛选、LAB协调和保守羽化逻辑。
- `scripts/run_abcd_rgb_controlnet_color_1500_to_1900_and_infer20.sh`
  - 先续训再使用`generate_with_mask(2).py`推理20张。

### 输入和输出

- 初始Controller：
  `logs/abcd_rgb_controlnet_continue_395_to_1500/checkpoints/rgb_controlnet_gs-1500.pt`
- 新实验目录：`logs/abcd_rgb_controlnet_color_1500_to_1900`
- 预期最终Controller：
  `logs/abcd_rgb_controlnet_color_1500_to_1900/checkpoints/rgb_controlnet_gs-1900.pt`
- 预期20张推理目录：
  `inference_abcd_rgb_controlnet_color_1500_to_1900_generate_mask_2_20`

### 运行中修正

首次调用`generate_with_mask(2).py`完成20次采样后，完整性检查发现编号0、4、8
的裁剪Mask面积为0。原因是该旧推理文件会让部分裁剪后空Mask继续进入DDIM并
计入样本数，并非Controller生成或训练异常。现已在DDIM之前增加空Mask跳过
逻辑，修正后的20个有效样本另存到：

`inference_abcd_rgb_controlnet_color_1500_to_1900_generate_mask_2_valid20`

保留首次目录作为问题证据，不覆盖或混入修正结果。

### 实际训练与推理结果

- 6步GPU冒烟测试真实触发了VAE解码反传：
  - `loss_rgb_reconstruction_raw=0.0713`
  - 当时渐增权重为0.015，加权项为0.00107
  - 无OOM、NaN或反向传播错误
- 正式训练从累计1500步完整运行至1900步：
  - 最后阶段`train/loss_simple_epoch=0.16224`
  - `train/loss_rgb_reconstruction_raw_epoch=0.08145`
  - `train/loss_rgb_reconstruction_epoch=0.00244`
  - 完整颜色权重为0.03
  - `val/loss_simple_ema=0.11127`
- 最终Controller：
  `logs/abcd_rgb_controlnet_color_1500_to_1900/checkpoints/rgb_controlnet_gs-1900.pt`
  （约19MB）
- 修正版推理目录七个子目录均各有20个文件，20张Mask全部非空，Mask像素数
  范围为442至1236：
  `inference_abcd_rgb_controlnet_color_1500_to_1900_generate_mask_2_valid20`
- 放大肉眼抽查：
  - 没有重新出现大面积马赛克，Mask外PCB保持完整。
  - 缺陷颜色整体会跟随局部绿、青、铜和深色基板，明显偏离PCB色域的块状颜色
    较少。
  - 部分缺陷非常弱，存在颜色融合改善但缺陷可见性下降的倾向。
  - 当前推理同时启用了`generate_with_mask(2).py`默认的小缺陷LAB协调、4像素
    羽化、0.7羽化强度和0.72最小alpha；下一轮应先减弱推理后处理并检查
    `raw-image`，再判断是否需要继续提高训练颜色损失，避免把后处理造成的缺陷
    变淡错误归因于Controller。

## 2026-07-30 第三轮：防止缺陷消失

### 问题定位

对第二轮20张有效结果比较`raw-image`、最终`image`和`ori`：

- 羽化后平均保留约90.3%的Mask内变化强度，羽化会加剧变淡但不是根因。
- 样本2、7、10在羽化前的Mask内平均像素变化已经只有约3.57、3.00和
  2.63（0至255尺度），说明部分缺陷在后处理之前就接近消失。
- 第二轮20张全部启用了小缺陷LAB协调和4像素强羽化。

可能原因是0.03的逐像素RGB重建面对“一种正常上下文对应多种缺陷外观”时趋向
回归背景色中位数；同时VAE解码目标已经削弱部分微小缺陷。

### 第三轮训练策略

- 从第一轮原始1500步Controller重新分支，不继承第二轮1900步的低对比倾向。
- 训练300步，累计到1800步。
- RGB重建权重从0降至0.01，不再使用0.03。
- 使用原异常RGB图测量真实缺陷相对Mask外12像素环带的对比度；颜色目标仍使用
  可达到的VAE解码图。
- 根据原图目标对比度给颜色重建样本加权：

```text
w_color = clamp(C_target / 0.05, 0, 1)
```

低对比/VAE难表达样本不会以同等强度推动逐像素颜色回归。

- 新增缺陷可见性下限：

```text
C_target = mean_M(abs(original_anomaly - mean_ring))
C_pred   = mean_M(abs(pred_rgb - mean_ring))
L_visibility = relu(0.8 * C_target - C_pred)
```

- 可见性权重从0渐增至0.01。只有预测缺陷低于原图目标对比度80%时产生梯度，
  不会持续无上限增强缺陷。
- RGB和可见性损失仍只在`t <= 399`、每4步计算一次。
- 暂不加入边界环重建损失。
- EA、ES、Attention-LoRA、主UNet、VAE和文本编码器继续冻结。

配置：
`configs/experiments/abcd_rgb_controlnet_visibility_1500_to_1800.yaml`

运行脚本：
`scripts/run_abcd_rgb_controlnet_visibility_1500_to_1800_and_infer20.sh`

### 第三轮推理策略

- 使用用户指定的`generate_with_mask(2).py`。
- 关闭小缺陷LAB颜色协调。
- 羽化改为1像素、0.2强度、0.95最小alpha。
- 保持FP32、固定seed 42和200步确定性DDIM。
- 空Mask继续在DDIM前跳过。

预期最终Controller：
`logs/abcd_rgb_controlnet_visibility_1500_to_1800/checkpoints/rgb_controlnet_gs-1800.pt`

预期输出：
`inference_abcd_rgb_controlnet_visibility_1500_to_1800_no_lab_feather1_valid20`

### 第三轮实际训练与推理结果

- 训练明确绑定`CUDA_VISIBLE_DEVICES=0`，设备为`NVIDIA GeForce RTX 4090`，
  使用16-bit AMP；无OOM、NaN或训练中断。
- 从原始1500步Controller完成300步训练，最终累计1800步：
  `logs/abcd_rgb_controlnet_visibility_1500_to_1800/checkpoints/rgb_controlnet_gs-1800.pt`
  （约19MB）。
- 最后一个epoch的平均指标：
  - `train/loss_simple_epoch=0.14765`
  - `train/loss_rgb_reconstruction_raw_epoch=0.07712`
  - `train/loss_rgb_reconstruction_epoch=0.000771`
  - `train/loss_rgb_visibility_raw_epoch=0.003721`
  - `train/loss_rgb_visibility_epoch=0.0000372`
  - `val/loss_simple_ema=0.19414`
- 两个辅助项远小于扩散主损失，未出现颜色/可见性项压过扩散目标的情况。
- 使用`generate_with_mask(2).py`完成20张、每张200步确定性DDIM推理。输出目录
  七个子目录均各有20个文件，20张Mask全部非空：
  `inference_abcd_rgb_controlnet_visibility_1500_to_1800_no_lab_feather1_valid20`

### 与第二轮同一批20张的可见性比较

指标为Mask内生成图相对输入正常图的平均绝对RGB变化，范围为0至255。两轮使用
相同seed和相同有效样本顺序。

- 第二轮1900步：
  - 羽化前中位数`7.324`
  - 最终图中位数`6.760`
  - 后处理变化保留率中位数`0.902`
- 第三轮1800步：
  - 羽化前中位数`8.106`
  - 最终图中位数`8.106`
  - 后处理变化保留率中位数`1.000`
- 最终可见差异中位数提高约20%，20张中有15张的最终可见差异高于第二轮。
- 这说明关闭LAB强协调并减弱羽化，配合较弱颜色重建和可见性下限，确实扩大了
  缺陷保留优势；没有重新出现普遍的后处理消隐。
- 但样本2、7、10的最终变化仍只有约`2.96`、`2.79`和`2.17`，肉眼依然很淡。
  当前剩余问题主要发生在扩散生成本身，而不是最终融合。下一轮若继续优化，应
  针对低对比样本提高训练期可见性命中率，而不是继续降低羽化或全局提高RGB
  重建权重。

### 使用0730推理管线的严格同样本复核

> 当前分支已删除像素自适应向内羽化。下列羽化数值仅用于记录旧实验条件，
> 新推理脚本统一使用二值 mask 硬合成。

为排除`generate_with_mask(2).py`的小缺陷筛选和配对顺序影响，另用1800权重
完整复用0730的`generate_with_mask.py`推理条件：

- 全局一对一结构匹配；
- 64/128/256自适应patch；
- `max_mask_bbox_side=128`；
- 2像素自适应羽化；
- FP32、seed 42、200步DDIM、eta 0。

复现脚本：
`scripts/run_abcd_rgb_controlnet_visibility_1800_infer0730.sh`

输出目录：
`0730_style_abcd_rgb_controlnet_visibility_1800`

完整性和可比性检查：

- `image`、`raw-image`、`mask`、`image-mask`、`ori`、`recon`、`metadata`
  均各有20个文件；
- 与`0730_abcd_rgb_controlnet_latent_1500`逐编号比较，20张的
  `mask_source`、`normal_source`、`reference_defect`和`crop_box`
  全部一致，共80项无差异。

严格同样本结果：

- 最终Mask内变化中位数：`27.537 -> 29.390`；
- 最终Mask内变化均值：`26.783 -> 29.531`；
- 20张中15张的最终缺陷变化更强；
- 相对真实缺陷的变化强度比中位数：`0.594 -> 0.649`，更接近理想值1；
- 生成图与真实缺陷的Mask内RGB误差中位数：`33.399 -> 31.813`，误差降低。

因此，在0730完全相同的输入和后处理下，1800权重整体优于1500权重。此前使用
两套推理程序、且20张Mask没有重合的比较混入了样本与patch策略差异，不能用于
判断权重本身优劣。

本轮相对0730训练的准确改动是：

1. 不从头训练Control分支，而是加载1500步Controller后续训300步至1800；
2. 新增权重0.01的Mask内RGB重建损失；
3. 新增权重0.01的缺陷可见性下限损失；
4. Control注入尺度仍为`[1.0, 0.75, 0.5, 0.25]`，没有提高显式注入系数。

### 当前保留基线与代码清理

当前基线固定为1800步Controller：
`logs/abcd_rgb_controlnet_visibility_1500_to_1800/checkpoints/rgb_controlnet_gs-1800.pt`

固定20张0730同条件推理结果：
`0730_style_abcd_rgb_controlnet_visibility_1800`

后续低成本实验表明，单独提高Control注入scale或提高可见性hinge损失都不能稳定
改善颜色和块状结构。因此已删除这两组实验的配置、脚本、权重、日志和推理结果。

可见性hinge损失也已从训练代码中移除，包括构造参数、权重调度、预测对比度计算
及日志字段。已经训练好的1800权重不受影响，因为这些逻辑只在训练时使用。RGB
重建损失和用于筛选低对比训练样本的目标对比度计算继续保留，环形上下文参数改名
为`rgb_reconstruction_context_pixels`。

下一步以1800权重为起点讨论并实现更丰富的ControlNet结构，不再继续调大现有
轻量分支的标量注入权重或可见性损失。

### Seed 43跨批次不重复的1500张推理

最终采用1800步Controller、seed 43、DDIM 200步、eta 0、FP32和0730同款
自适应patch/羽化配置生成。为避免此前三轮只改变随机种子、却重复使用同一组
正常图和Mask配对的问题，数据集增加了
`global_exclude_metadata_dirs`：后续批次在全局匈牙利匹配时排除前序批次已使用
的正常图与Mask路径组合。

完整审计进一步发现，原始数据中存在文件名不同但像素内容完全相同的Mask。因此，
仅按文件路径去重仍会留下语义重复。最终筛选规则改为：

`(normal_source, SHA256(mask文件内容))`

复现入口：
`scripts/run_rgb_controlnet_1800_diverse1500_seed43.sh`

最终目录：
`generated_d_rgb_controlnet_1800_diverse1500_seed43/final_1500/pcb/GE2-C`

来源构成：

- 原seed43批次：500张；
- 第二批seed43：494张；
- 第三批seed43：506张。

第三批共保留509个候选，用于替换内容重复的Mask配对。最终目录采用硬链接整理
图像，元数据重新编号，并记录原批次、原编号和Mask内容哈希。选择清单位于：
`generated_d_rgb_controlnet_1800_diverse1500_seed43/final_1500/selection_manifest.json`

最终全量审计结果：

- `image`、`image-mask`、`mask`、`ori`、`raw-image`、`recon`和`metadata`
  均为1500个文件，编号连续为0到1499；
- 9000个PNG全部可完整解码；
- 1500个Mask全部非空；
- 1500个正常图路径与Mask内容组合全部唯一；
- 1500个正常图路径与Mask路径组合全部唯一；
- 1500张最终生成图的SHA-256全部唯一。

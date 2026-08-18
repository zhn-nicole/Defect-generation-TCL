# 测试修改

## 2026-07-22：D产品首轮500张小缺陷生成

### 目标

- 从正常D产品图片中生成500张小缺陷图片；
- 每张正常图最多使用一次；
- 每个缺陷mask最多使用一次；
- 不要求沿用历史的固定mask/正常图配对；
- 在所有可选配对中最小化总结构差异，而不是让每个mask独立选择Top-1；
- 推理前过滤面积或包围盒过大的mask；
- 生成结果继续保留同名PNG mask和metadata，便于后续导出同名JSON。

### 代码修改

`generate_with_mask.py`新增参数：

- `--global_one_to_one`：使用匈牙利算法执行全局一对一结构匹配；
- `--max_mask_area_ratio`：过滤面积占整图比例过大的mask，`0`表示关闭；
- `--max_mask_bbox_side`：过滤包围盒宽或高超过阈值的mask，`0`表示关闭。

`ldm/data/personalized.py`新增逻辑：

1. 在结构检索前读取并过滤mask；
2. 计算每个保留mask与所有正常图的结构匹配代价；
3. 用`scipy.optimize.linear_sum_assignment`求解总成本最低的一对一分配；
4. 每个正常图和每个mask在该轮最多出现一次；
5. metadata额外记录mask面积、面积比例、包围盒尺寸和全局匹配状态。

当`--num_samples`超过唯一分配数量时，推理会直接报错，不再进入下一轮静默重复配对。

### 首轮建议参数

建议先以小缺陷阈值运行一次数据初始化检查：

```bash
--num_samples 500 \
--structure_match_top_k 5 \
--match_selection top \
--normal_candidates_per_mask 1 \
--global_one_to_one \
--max_mask_area_ratio 0 \
--max_mask_bbox_side 128 \
--native_patch \
--feather_pixels 2 \
--seed 42
```

首轮关闭面积比例过滤，只限制原始完整mask的包围盒宽、高均不超过128像素。这样mask能够完整落入256×256原生patch，并在四周保留至少约64像素上下文。正式推理前必须查看控制台打印的保留mask数量：只有可用mask和正常图都不少于500时，才能形成500个唯一配对。

过滤统计发生在`crop_native_patch_around_mask`之前，使用原始完整mask坐标。判断mask能否完整进入patch应使用包围盒宽、高，而不能只比较mask面积：例如面积很小的`400×20`细长mask依然无法完整放进256×256 patch。

如果只要求“不裁断mask”，可以设置`--max_mask_bbox_side 256`；如果目标是生成小缺陷并为周围结构保留足够上下文，首轮推荐`128`。

### 注意事项

- 全局匹配模式要求每个mask存在同名参考缺陷图，否则该mask不能参与结构代价计算；
- 当前全局模式计算完整的mask×正常图代价矩阵，`structure_match_top_k`用于启用结构检索，但最终优化考虑全部正常图，避免局部Top-K冲突导致无法覆盖500张正常图；
- 大写`OK`标签只在JSON转PNG mask时通过`--source_label OK`处理，模型异常名仍保持`GE2-C`；
- 对256×256原生patch，`--max_mask_bbox_side 128`能为缺陷周围保留上下文；`256`只保证理论上可以容纳，不保证留有上下文；
- 首轮生成后应检查500张正常图是否全部唯一、mask是否全部唯一、缺陷是否越界以及小缺陷是否被羽化削弱。

### 新数据标签映射决定

已确认新JSON中的大写`OK`是缺陷polygon标签。采用最简单且不破坏原始标注的方案：

- 不批量改写原始JSON中的`OK`；
- JSON转PNG mask时传入`--source_label OK`；
- 转换后的异常目录和模型推理参数继续使用`GE2-C`，以兼容现有`pcb+GE2-C` embedding/checkpoint；
- 模型训练和推理实际读取PNG mask，不读取polygon的`OK`或`ACT-C`字符串；
- 若下游分割系统要求`ACT-C`，只在生成同名JSON时把输出shape的label统一写成`ACT-C`。

即：`OK(JSON源标签) → GE2-C(PNG目录/模型类别) → ACT-C(可选的下游输出标签)`。

### 本地验证

已使用现有`data_act_50x_mvtec_exact`做不加载扩散模型的匹配测试。此前验证同时启用了0.5%面积阈值，用于验证两个过滤器可以共同工作：

- 原始mask：473；
- 使用`max_mask_area_ratio=0.005`和`max_mask_bbox_side=128`后保留236；
- 现有正常图只有113张，因此全局分配得到113对；
- 113个mask全部唯一；
- 113张正常图全部唯一；
- 首尾样本均能正确返回256×256 image/mask、面积统计与匹配来源。

该结果验证了一对一约束和过滤逻辑。D产品正式数据若包含500张正常图，仍需先确认过滤后至少保留500个带参考图的mask，才能生成500张无重复的一对一结果。

## 生成结果同名JSON标注方案（暂不修改代码）

### 目标

分割模型训练需要生成图片与缺陷标注一一对应。计划在生成完成后，根据最终保存的全尺寸PNG mask自动导出LabelMe JSON，不重新人工描绘全部缺陷。

目标目录结构：

```text
generated_D_500/
├── images/
│   ├── 0.png
│   ├── 1.png
│   └── ...
├── masks/
│   ├── 0.png
│   ├── 1.png
│   └── ...
├── annotations/
│   ├── 0.json
│   ├── 1.json
│   └── ...
└── metadata/
    ├── 0.json
    ├── 1.json
    └── ...
```

### 标注来源

JSON以生成目录最终保存的`mask/N.png`为权威标注来源，不直接盲目复制ABC原始JSON。原因是最终PNG mask已经处于生成图片的完整尺寸和最终坐标系，可以覆盖以下情况：

- native patch裁剪后回贴；
- 输入mask与目标正常图尺寸不一致时的最近邻缩放；
- 后续可能增加的平移或位置调整；
- 输出图片从源文件名改成连续编号。

当前计划保持`local_registration=false`和`placement_search=false`，但仍从最终mask导出JSON，以避免依赖这些假设。

### 转换步骤

对每个生成样本`N`执行：

1. 读取`image/N.png`和`mask/N.png`；
2. 检查两者宽、高完全一致；
3. 将mask以阈值127二值化；
4. 查找外部连通区域轮廓；
5. 将每个有效轮廓转换成LabelMe polygon点集；
6. 过滤空区域、极小噪点和少于3个点的无效polygon；
7. 保留多个独立连通区域为多个`shape`，不强行合并；
8. 输出`annotations/N.json`；
9. 写出后将JSON polygon重新栅格化，与原PNG mask做一致性检查。

### JSON字段约定

计划输出LabelMe兼容格式：

```json
{
  "version": "1.0.0",
  "flags": {},
  "shapes": [
    {
      "label": "ACT-C",
      "points": [[x1, y1], [x2, y2], [x3, y3]],
      "group_id": null,
      "shape_type": "polygon",
      "flags": {}
    }
  ],
  "imagePath": "0.png",
  "imageData": null,
  "imageHeight": 2056,
  "imageWidth": 2464,
  "label": null
}
```

约定：

- 输出shape标签统一使用`ACT-C`，供下游分割模型训练；
- `imagePath`只写生成图片文件名，不保留原始服务器绝对路径；
- `imageData`固定为`null`，避免JSON体积过大；
- `imageHeight/imageWidth`从实际生成图片读取，不硬编码；
- JSON文件名、图片文件名和mask文件名stem必须完全一致。

### Polygon精度策略

第一版优先保证标注不丢失，不做激进轮廓简化。若原始轮廓点过多，再使用很小的Douglas-Peucker容差进行简化，并要求重新栅格化后的mask IoU不低于0.995。达不到该阈值时保留原始密集轮廓。

对于孔洞：LabelMe普通polygon不能直接表达一个shape内部的洞。ACT-C首轮数据若出现带孔mask，暂时保留PNG mask作为训练时的权威标签，并在JSON导出报告中单独记录；后续根据分割训练框架决定拆分polygon或直接使用PNG mask。

### 羽化与标签范围

推理使用`feather_pixels=2`时，边缘像素的视觉缺陷强度会降低，但计划仍用原始二值mask作为监督标签，不根据羽化alpha缩小polygon。理由是异常生成严格限制在该mask内，且保持与输入缺陷标注一致。

这会产生少量边缘弱标签，因此首轮需要重点检查极小缺陷是否因羽化而几乎不可见。若出现该问题，优先删除低质量生成样本或针对小mask调整羽化，而不是人工重画全部polygon。

### 自动检查

计划导出时生成汇总报告，至少包含：

- 生成图片数量、PNG mask数量、JSON数量；
- 缺失或同名不匹配数量；
- 空mask数量；
- 每张图polygon数量；
- mask面积和包围盒分布；
- polygon重新栅格化与PNG mask的IoU；
- 越界坐标数量；
- 带孔mask数量；
- 对应的正常图、源mask和匹配分数（读取生成metadata）。

强制条件：

- 500张生成图必须对应500张mask和500个同名JSON；
- polygon坐标必须位于图像范围内；
- JSON回栅格化mask与PNG mask的IoU应不低于0.995；
- 空mask和无polygon JSON数量必须为0。

### 人工质量复核

自动导出不能判断缺陷是否真实可见。首轮500张生成后建议人工检查至少100张，并覆盖：

- 不同ABC来源mask；
- 最小、典型和接近128×128上限的mask；
- 最好、中位和最差结构匹配分数；
- 不同D产品拍摄位置和方向。

人工检查缺陷可见度、贴图伪影、结构破坏、mask覆盖范围和羽化后边界。失败样本应从分割训练集删除，而不是继续作为有噪声标签使用。

### 暂不实施

本节当前仅记录设计，尚未新增mask转JSON脚本，也未修改`generate_with_mask.py`。正式500张推理完成并确认输出目录后，再实现独立的后处理导出脚本，避免影响现有生成流程。

## 2026-07-23：data_first_test训练/推理数据转换

### 输入审计

- `T4-ABCD-generation/Images`：实际1973张，不是口头记录的1976张；
- `T4-ABCD-generation/Annotations`：1973个JSON，与图片stem全部一一对应；
- polygon：2130个`OK`和201个`ACT-C`，共2331个，205张图片包含多个polygon；
- 缺陷图片分辨率：1443张2464×2056、330张2456×2058、200张1024×965；
- `D-normal/Q16 ACT NF`：535张正常图；
- 所有JSON声明尺寸与实际图片尺寸一致。

### 转换实现

新增`scripts/prepare_first_test_mvtec.py`，直接读取当前目录，不要求重新整理成`true/detect`结构。转换结果使用：

```text
data_first_test_mvtec/pcb/
├── train/good/                 # 535张D正常图，供推理选择
├── test/GE2-C/                 # 1973张ABCD真实缺陷图，供生成模型训练
├── ground_truth/GE2-C/         # 1973张同编号PNG mask
└── manifest.json               # 新编号到源图/源JSON的追溯关系
```

转换同时接受大写`OK`和`ACT-C`，多个polygon合并到同一二值mask，模型内部异常名继续使用`GE2-C`。

由于样本超过999，训练加载器原有的“文件名前3位排序”已改为按完整数字stem排序；mask文件会先去掉`_mask`再排序，避免1973张图和mask错配。

### mask尺寸QA与首轮训练范围

1973个mask均非空。完整mask包围盒最长边分布：中位数190、75分位364、最大2098像素；只有700个不超过128，1223个不超过256，另有750个超过256并会被当前256×256中心裁剪截断。

首轮目标是小缺陷，因此训练和推理统一选择`bbox width/height <= 128`：

- 可用小缺陷样本：700；
- 固定验证样本：64；
- 实际训练样本：636；
- D正常图：535；
- 全局一对一最多形成535组，按匹配分数从好到差排序，首轮输出前500组。

训练数据加载器新增`max_mask_bbox_side`，在native patch裁剪前过滤，避免将大mask截断后作为错误监督。

### 首轮训练配置

配置：`configs/experiments/first_test_abcd_small_attention_lora_r4_1500.yaml`

- native patch：256×256；
- batch size：4；
- train mask bbox：不超过128；
- embedding学习率：`5e-4`；
- spatial encoder学习率：`1e-5`（代码中为embedding LR的0.02）；
- Attention LoRA：rank 4、alpha 4、学习率`1e-5`；
- embedding正则：`2e-6`；
- warmup：100 step；
- 100～1500 step保持峰值学习率；
- checkpoint：500、1000、1500；
- 总训练：1500 step，约9.4个训练集epoch。

选择1500 step是因为历史1000～2500结果变化已较小；首轮保存三个节点可复核是否提前饱和。没有提高LoRA学习率，因为强度消融显示放大Attention LoRA对结果影响很小，本轮重点是新数据和D产品适配，而不是扩大LoRA扰动。

同机RTX 4090历史Attention LoRA训练500 step约2分6秒，1500 step纯训练约6分20秒；考虑本轮1973张全尺寸图的初始化裁剪、checkpoint和I/O，预计训练约8～12分钟。若GPU、磁盘或显存模式不同，该时间不适用。

### 首轮训练与500张推理脚本

脚本：`scripts/run_first_test_abcd_small_1500_and_infer500.sh`

脚本先训练1500 step，再使用：

- 700个小mask候选；
- 535张D正常图；
- 全局一对一最小总结构代价；
- 选择匹配分数最好的前500组；
- DDIM 200、eta 0、seed 42；
- feather 2、FP32；

生成500张。当前仅准备脚本，尚未启动正式训练和推理。

### 转换后验证结果

- 输出目录大小约3.0GB；
- `train/good`：535张；
- `test/GE2-C`：1973张；
- `ground_truth/GE2-C`：1973张；
- 空mask：0；
- 训练加载器实测：636 train、64 validation，首样本image/mask均为256×256；
- 全局匹配实测：700个合格小mask、535张正常图，得到535个一对一配对；
- 匹配分数排序后的前500组包含500个唯一mask和500张唯一正常图；
- 前500组结构分数范围约0.811～0.989；
- 全局匹配表构建在本机约2分钟，不包含扩散推理。

按历史DDIM 200步单张约4秒估算，500张FP32推理约35～45分钟；训练约8～12分钟，因此训练加匹配和推理的完整脚本预计约45～60分钟。实际时间受GPU占用和全尺寸图片I/O影响。

数据隔离要求：1973张ABCD缺陷中的D缺陷不得与后续分割模型的D验证集100张或D测试集400张来自同一图片/同一实物样本，否则会产生评估泄漏。当前转换只验证文件和标注格式，没有外部验证/测试清单可用于自动排重。

## 2026-07-23：ABCD 小缺陷 LoRA 训练中断与续训

- 首次运行 `first_test_abcd_small_attention_lora_r4_1500` 在 global step 578 后异常退出，错误为 PyTorch 模块遍历时遇到 function 对象（`AttributeError: 'function' object has no attribute '_backward_hooks'`）。训练数据和显存未见异常。
- 异常回调已完整保存 global step 579 的 `spatial_encoder_gs-579.pt`、`embeddings_gs-579.pt` 和 `attention_lora_gs-579.pt`。
- 新增续训配置 `configs/experiments/first_test_abcd_small_attention_lora_r4_continue_579_to_1500.yaml`：从 579 起计，训练 921 step，最终产物步数仍为 1500；其余学习率、LoRA rank/alpha、bbox<=128 等参数不变。
- 新增续训+推理脚本 `scripts/continue_first_test_abcd_579_to_1500_and_infer500.sh`。推理仍为 500 张全局一对一匹配、bbox<=128、feather=2、DDIM 200、FP32。
- 注意：这种三类权重续训保留了模型参数，但 AdamW 优化器动量会重新初始化。
- 从 579 续训后在累计 step 817 后再次触发同类异常，已保存 step 818 三类权重。新增 `continue_818_to_1500` 配置/脚本，剩余 682 step，并关闭 Lightning 进度条以避免超大量终端刷新并保留可诊断的完整错误输出。
- 脱离交互会话后仍在累计 step 883 后复现 PyTorch module `__dict__` 异常，排除终端信号。日志同时持续警告 tokenizer 初始化后 fork worker，因此从 step 884 起把 DataLoader `num_workers` 设为 0，取消多进程取数；训练数据及模型超参数不变。
- `num_workers=0` 的 step 884 续训在模型初始化期间就出现 Python 标准库随机对象错位（正则解析器将 `Tokenizer` 当作 list），因此排除 DataLoader worker。主机当时 RAM 62 GiB/available 47 GiB，但 2 GiB swap 已全部占满，load average 约 12.7。连续出现 `function`/`None`/`Tokenizer` 等无关类型替换属于当前主机/Python 运行状态的内存级异常，建议重启主机或至少重置 swap 后，从已完整保存的 step 884 继续。

## 设备重启后的恢复运行记录

### 当前可恢复状态

当前最后一个确认完整的累计训练节点为step 884，以下三个文件必须同时存在：

```text
logs/first_test_abcd_small_attention_lora_r4_continue_866_to_1500/checkpoints/
├── attention_lora_gs-884.pt
├── embeddings_gs-884.pt
└── spatial_encoder_gs-884.pt
```

不要使用只有864字节的`last.ckpt`恢复模型；本项目在冻结主模型时会清空Lightning checkpoint主体。续训应通过`--anomaly_init_checkpoint_dir`和`--anomaly_init_checkpoint_step 884`加载上面三类独立权重。

重启后先进入项目和环境：

```bash
cd /home/user/project/anomalydiffusion-master
source /home/user/anaconda3/bin/activate anomalydiffusion
```

可选的重启后检查：

```bash
free -h
nvidia-smi
ls -lh \
  logs/first_test_abcd_small_attention_lora_r4_continue_866_to_1500/checkpoints/*_gs-884.pt
```

预期swap占用应明显下降，GPU应有足够空闲显存，三个step 884文件均应存在。

### 推荐的唯一恢复命令

直接运行续训和推理一体脚本：

```bash
bash scripts/continue_first_test_abcd_884_to_1500_and_infer500.sh
```

该命令的执行顺序是：

1. 从累计step 884的embedding、spatial encoder和Attention LoRA权重恢复；
2. 再训练616 step，最终累计到step 1500；
3. 保存累计step 1500的三类权重；
4. 自动进行全局一对一mask匹配；
5. 在535张D正常图中选择匹配质量最好的500组并生成500张图片。

建议重启后的第一次运行使用前台命令，不使用`nohup`，便于确认主机状态恢复后不再出现随机Python对象损坏。训练成功后脚本会自动进入推理，不需要再输入第二条命令。

### 完整训练命令

一体脚本中的训练命令等价于：

```bash
/home/user/anaconda3/envs/anomalydiffusion/bin/python main.py \
  --base \
    configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml \
    configs/latent-diffusion/anomalydiffusion-4090-native.yaml \
    configs/experiments/first_test_abcd_small_attention_lora_r4_continue_884_to_1500.yaml \
  --mvtec_path data_first_test_mvtec \
  --run_dir_name first_test_abcd_small_attention_lora_r4_continue_884_to_1500 \
  --anomaly_init_checkpoint_dir \
    logs/first_test_abcd_small_attention_lora_r4_continue_866_to_1500/checkpoints \
  --anomaly_init_checkpoint_step 884 \
  --seed 23 \
  --scale_lr False \
  --max_steps 616 \
  --train True \
  --no-test True
```

训练参数归档：

- 目标累计step：1500；
- 本次恢复后实际训练：616 step；
- native patch：256×256；
- batch size：4；
- 小缺陷过滤：原始完整mask包围盒最长边不超过128像素；
- 合格mask：700个，其中训练636个、固定验证64个；
- embedding学习率：`5e-4`；
- spatial encoder学习率：`1e-5`；
- Attention LoRA范围：UNet全部32个CrossAttention模块的Q、K、V和输出投影；
- LoRA rank：4；
- LoRA alpha：4；
- LoRA可训练参数：862,720；
- LoRA学习率：`1e-5`；
- embedding正则权重：`2e-6`；
- scheduler：`LambdaWarmUpHoldCosineScheduler`；
- 原始warmup：100 step；恢复时使用`training_step_offset=884`保持累计调度位置；
- 峰值保持到累计step 1500；
- seed：23；
- DataLoader worker：0，用于规避当前环境中的fork风险；
- Lightning进度条：关闭；
- 主扩散模型保持冻结，只训练embedding、spatial encoder和Attention LoRA。

训练成功后应重点确认：

```text
logs/first_test_abcd_small_attention_lora_r4_continue_884_to_1500/checkpoints/
├── attention_lora_gs-1500.pt
├── embeddings_gs-1500.pt
└── spatial_encoder_gs-1500.pt
```

### 完整推理命令

训练成功后，一体脚本自动执行的推理命令等价于：

```bash
/home/user/anaconda3/envs/anomalydiffusion/bin/python generate_with_mask.py \
  --config \
    configs/experiments/first_test_abcd_small_attention_lora_r4_continue_884_to_1500.yaml \
  --data_root data_first_test_mvtec \
  --mask_root data_first_test_mvtec/pcb/ground_truth \
  --sample_name pcb \
  --anomaly_name GE2-C \
  --checkpoint_dir \
    logs/first_test_abcd_small_attention_lora_r4_continue_884_to_1500/checkpoints \
  --checkpoint_step 1500 \
  --output_root \
    inference_first_test_abcd_small_attention_lora_r4_1500_global500_feather2_fp32 \
  --num_samples 500 \
  --batch_size 1 \
  --seed 42 \
  --native_patch \
  --structure_match_top_k 5 \
  --match_selection top \
  --normal_candidates_per_mask 1 \
  --global_one_to_one \
  --max_mask_area_ratio 0 \
  --max_mask_bbox_side 128 \
  --ddim_steps 200 \
  --ddim_eta 0 \
  --feather_pixels 2 \
  --adaptive_feather \
  --full_precision
```

推理参数归档：

- 输入正常图：`data_first_test_mvtec/pcb/train/good`中的535张D正常图；
- mask候选：700个bbox最长边不超过128像素的小缺陷mask；
- 输出数量：500张；
- 配对策略：全局Hungarian一对一最优匹配；
- 每张正常图最多选择一次，每个mask最多选择一次；
- 先计算535组全局配对，再按结构匹配分数选择最好的前500组；
- 单mask局部候选top-k：5；
- native patch：256×256；
- DDIM步数：200；
- DDIM eta：0；
- 推理seed：42；
- 羽化：2像素并启用自适应羽化；
- 精度：FP32；
- 输出目录：`inference_first_test_abcd_small_attention_lora_r4_1500_global500_feather2_fp32`。

### 本轮代码和数据改动留档

本轮已实施的改动如下：

- 新增`scripts/prepare_first_test_mvtec.py`，将`data_first_test`中的ABCD缺陷图片/JSON和D正常图转换为当前模型使用的MVTec目录；
- 生成`data_first_test_mvtec/pcb`，包含535张D正常图、1973张ABCD缺陷图、1973张合并polygon后的二值mask及追溯manifest；
- `OK`和`ACT-C`均按缺陷标签读取，模型内部统一使用异常类别名`GE2-C`；
- 修复`ldm/data/personalized.py`超过999张样本时只按文件名前三位排序的问题，改为完整数字stem排序；
- 训练数据加载器新增`max_mask_bbox_side`，在256×256 native patch裁剪前过滤大缺陷，避免大mask被裁断后作为错误监督；
- `generate_with_mask.py`新增/启用小mask过滤参数`max_mask_bbox_side`和`max_mask_area_ratio`；
- `generate_with_mask.py`新增全局Hungarian一对一匹配`global_one_to_one`，避免同一D正常图或同一mask反复被选；
- 全局匹配结果按结构分数排序，使首轮500张优先使用质量最好的500组；
- 首轮正式配置保持Attention LoRA rank 4/alpha 4、embedding `5e-4`、LoRA `1e-5`和累计1500 step；
- 新增step 579、818、866、884各阶段的续训配置和脚本，用于保留异常退出前已经完成的权重；
- 最终恢复配置固定为
  `configs/experiments/first_test_abcd_small_attention_lora_r4_continue_884_to_1500.yaml`；
- 最终恢复脚本固定为
  `scripts/continue_first_test_abcd_884_to_1500_and_infer500.sh`；
- 生成结果JSON导出方案目前只记录在README中，尚未实现mask转LabelMe JSON脚本，也没有修改本次训练/推理流程。

### 重启后的异常处理边界

如果重启后仍出现`function`、`None`、`Tokenizer`等无关对象随机替换，立即停止，不要连续反复续训。这类错误不是正常loss波动，也不是某张坏图，应先检查主机RAM、swap、系统日志或更换Python/PyTorch运行环境。

如果只是CUDA OOM，应先确认没有其他GPU任务；不要直接降低patch、batch或改成FP16，因为那会改变本次基线参数。若训练正常完成而推理OOM，再单独处理推理batch/显存，不改动step 1500权重。

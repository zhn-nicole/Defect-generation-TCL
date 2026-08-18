# PCB 训练与 Hungarian-LFS 推理分支

本分支基于官方 AnomalyDiffusion，集中维护 PCB 缺陷生成所需的训练优化和推理策略：

- 训练学习率 `5e-4`（使用 `--scale_lr False`）；
- embedding 正则权重 `2e-6`；
- mask 插值与 MaxPool 混合下采样，降低小缺陷在潜空间消失的概率；
- native-patch 训练，默认最大训练步数 1500；
- mask 引导的 Hungarian 全局匹配；
- 小/中/大缺陷默认生成比例 `85% / 10% / 5%`；
- DefectFill 风格 LFS，在同一匹配对的多个候选中选择 masked-LPIPS 最大者；
- 保留正常图背景，并保存生成结果、mask、原始图和 metadata。

本分支不包含数据集、生成结果、训练权重和日志，也不包含正在开发的分割模型评估改动。

## 环境和外部文件

先按 `environment.yaml` 创建环境，然后将基础 LDM 权重放到：

```text
models/ldm/text2img-large/model.ckpt
```

仓库只包含 `src/taming-transformers/taming/` 的轻量Python源码，不包含其示例数据。LPIPS/VGG辅助权重未随Git上传，首次使用时由taming工具下载，或由用户按照报错路径离线放置。

训练数据使用 MVTec 风格目录：

```text
<DATA_ROOT>/pcb/
├── train/good/
├── test/ACT-C/
└── ground_truth/ACT-C/
```

数据和权重受 `.gitignore` 保护，需要在每台设备上单独准备。

## 训练

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> python main.py \
  --spatial_encoder_embedding \
  --native_patch_training \
  --base \
    configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml \
    configs/latent-diffusion/anomalydiffusion-4090-abcd1800.yaml \
  --train True \
  --no-test True \
  --actual_resume models/ldm/text2img-large/model.ckpt \
  --mvtec_path <DATA_ROOT> \
  --run_dir_name anomaly-abcd1800-1500-lr5e4-reg2e6-hybridpool \
  --gpus "0," \
  --precision 32 \
  --max_steps 1500 \
  --scale_lr False \
  --init_word anomaly
```

训练权重保存在：

```text
logs/anomaly-abcd1800-1500-lr5e4-reg2e6-hybridpool/checkpoints/
├── embeddings.pt
└── spatial_encoder.pt
```

`logs/` 不会上传Git，需要另行复制到推理设备。

## Hungarian＋LFS推理

以下示例生成200张，保存到全新的输出目录：

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> \
TOKENIZERS_PARALLELISM=false \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python generate_with_mask_2.py \
  --data_root <DATA_ROOT> \
  --sample_name pcb \
  --anomaly_name ACT-C \
  --checkpoint_dir logs/anomaly-abcd1800-1500-lr5e4-reg2e6-hybridpool/checkpoints \
  --config configs/latent-diffusion/anomalydiffusion-4090-abcd1800.yaml \
  --base_config configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml \
  --actual_resume models/ldm/text2img-large/model.ckpt \
  --batch_size 1 \
  --num_samples 200 \
  --small_sample_ratio 0.85 \
  --medium_sample_ratio 0.10 \
  --large_sample_ratio 0.05 \
  --lfs_candidates_small 8 \
  --lfs_candidates_medium 4 \
  --lfs_candidates_large 1 \
  --output_root generated_abcd1800_lfs_ratio85_test200
```

`num_samples` 表示最终保存数量。LFS会为每个输出生成多个候选，因此DDIM进度条次数会大于200。

回退到单候选路径：

```bash
python generate_with_mask_2.py <其他参数> --no-lfs_enabled
```

## 相关文档

- `操作文档.md`：完整训练、mask生成和推理参数；
- `README_PCB_EXPERIMENT_ZH.md`：PCB实验演进与结果分析；
- `README_DEFECTFILL_ANALYSIS_ZH.md`：DefectFill论文方法与可借鉴设计。

## 分支范围

本分支名称：

```text
feature/pcb-training-hungarian-lfs
```

分割训练、LabelMe分割数据转换和mask实例指标将在独立分支维护，避免训练生成逻辑与下游评估逻辑混在同一提交中。

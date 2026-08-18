# PCB 分割训练与 Mask 评估说明

本分支用于 PCB 缺陷分割对比实验，包含训练数据整理、分割训练的数据加载兼容，以及基于实例 Mask IoU 的评估。仓库不包含数据集、生成结果、权重或日志。

## 1. 分支内容

- `scripts/prepare_segmentation_training_data.py`：将正常图和 LabelMe JSON 缺陷标注整理为训练目录，并把 `ACT-C` 多边形转为二值 Mask。
- `unet_utils/data_loader.py`：支持 JPG、JPEG、PNG、BMP、TIF、TIFF；按同名 stem 配对图像和 Mask；Mask 使用最近邻插值。
- `train-localization.py`：训练分割模型，支持 `--num_workers`。
- `test-localization.py`：增加实例级 Mask Recall、Precision、FP/Image，并保留 Pixel AUROC、Pixel AP、AU-PRO 等指标。

## 2. 数据目录

训练时，正常图来自 `--mvtec_path/pcb/train/good`，缺陷图和 Mask 来自 `--generated_data_path/pcb/<集合名>/image|mask`。

```text
data/segmentation/
├── common/
│   └── pcb/train/good/
├── exp1_ABC/
│   └── pcb/
│       ├── A/{image,mask}/
│       ├── B/{image,mask}/
│       └── C/{image,mask}/
├── exp2_ABC_Dgen/
│   └── pcb/
│       ├── A/{image,mask}/
│       ├── B/{image,mask}/
│       ├── C/{image,mask}/
│       └── D_generated/{image,mask}/
└── exp3_ABC_Dreal/
    └── pcb/
        ├── A/{image,mask}/
        ├── B/{image,mask}/
        ├── C/{image,mask}/
        └── D_real/{image,mask}/
```

每个缺陷集合中的图像和 Mask 必须同名，例如：

```text
image/A_0002.jpg
mask/A_0002.png
```

也兼容 `mask/A_0002_mask.png`。Mask 必须是单通道二值图，背景为 0，缺陷为 255。

测试集使用 MVTec 风格：

```text
data/segmentation/test_D/pcb/
├── test/
│   ├── good/*.jpg
│   └── ACT-C/*.jpg
└── ground_truth/
    └── ACT-C/*_mask.png
```

正常测试图不是计算缺陷 Mask Recall 的必要条件，但要衡量正常图误报以及完整的 image-level AUROC/AP，测试集中必须包含 `test/good`。

## 3. LabelMe 数据转换

源缺陷目录应包含 `Images` 和 `Annotations`，JSON 内只接受标签 `ACT-C`。下面的命令只生成 Mask 和清单，图像由用户自行复制：

```bash
python scripts/prepare_segmentation_training_data.py \
  --normal_root "$(pwd)/T4-D0normal" \
  --defect_root "$(pwd)/T4-defect-generation-D-realdefect193" \
  --output_root "$(pwd)/data/segmentation" \
  --accepted_label ACT-C \
  --skip_normal_copy \
  --skip_defect_copy
```

随后把正常图复制到：

```text
data/segmentation/common/pcb/train/good/
```

把 D 真实缺陷图复制到：

```text
data/segmentation/exp3_ABC_Dreal/pcb/D_real/image/
```

转换脚本会拒绝覆盖已有输出。重新转换前应先人工确认并处理旧目录，不要直接删除未知数据。

## 4. 三组训练命令

激活项目环境并选择空闲 GPU，例如：

```bash
conda activate anomalydiffusion
export CUDA_VISIBLE_DEVICES=5
export TOKENIZERS_PARALLELISM=false
```

实验 1：ABC：

```bash
python train-localization.py \
  --sample_name pcb \
  --generated_data_path data/segmentation/exp1_ABC \
  --mvtec_path data/segmentation/common \
  --save_path checkpoints/localization/exp1_ABC \
  --gpu_id 0 --bs 8 --lr 1e-4 --epochs 200 --num_workers 4
```

实验 2：ABC + D 生成数据：

```bash
python train-localization.py \
  --sample_name pcb \
  --generated_data_path data/segmentation/exp2_ABC_Dgen \
  --mvtec_path data/segmentation/common \
  --save_path checkpoints/localization/exp2_ABC_Dgen \
  --gpu_id 0 --bs 8 --lr 1e-4 --epochs 200 --num_workers 4
```

实验 3：ABC + D 真实数据：

```bash
python train-localization.py \
  --sample_name pcb \
  --generated_data_path data/segmentation/exp3_ABC_Dreal \
  --mvtec_path data/segmentation/common \
  --save_path checkpoints/localization/exp3_ABC_Dreal \
  --gpu_id 0 --bs 8 --lr 1e-4 --epochs 200 --num_workers 4
```

每组权重保存为对应 `--save_path/pcb.pckl`。三个实验使用不同的 `--save_path`，不会互相覆盖；重复运行同一目录则可能覆盖同名最佳权重。

## 5. 统一测试命令

三组模型必须使用完全相同的 D 测试集和阈值：

```bash
python test-localization.py \
  --sample_name pcb \
  --mvtec_path data/segmentation/test_D \
  --checkpoint_path checkpoints/localization/exp1_ABC \
  --gpu_id 0 \
  --pred_threshold 0.5 \
  --mask_iou_threshold 0.5 \
  --min_component_area 1 \
  --result_csv results/segmentation/exp1_ABC.csv
```

将 `--checkpoint_path` 和 `--result_csv` 分别替换为实验 2、实验 3 的路径即可。

## 6. 公司指标定义

预测概率先按 `--pred_threshold` 二值化，再把真实 Mask 与预测 Mask 各自拆成 8 邻域连通区域，通过 Hungarian 算法进行一对一匹配。

- TP：匹配后的 Mask IoU 严格大于 `--mask_iou_threshold`。
- Mask Recall@0.5：`TP / 真实缺陷实例数`。
- Mask Precision@0.5：`TP / 预测缺陷实例数`。
- FP/Image：未匹配预测实例数除以测试图片数。

`--min_component_area` 可过滤小于指定像素面积的预测连通区域。为保证三组实验可比，阈值必须先固定，不能根据每组测试结果单独调节。

## 7. 当前实验注意事项

- 训练脚本当前会在训练过程中读取 `--mvtec_path/pcb/test` 并据此保存最佳权重。严格对比时，应将这部分数据作为验证集，最终 400 张 D 测试集只能在模型与阈值冻结后评估一次，避免测试集泄漏。
- 数据加载器对每个缺陷子集合最多读取 500 对图像/Mask。
- 只含 D 缺陷图的测试集仍可计算 Mask Recall、Precision 和像素指标，但无法可靠评价正常图误报与 image-level AUROC/AP。
- 数据、权重、日志和结果目录均应保持在 Git 忽略范围内。

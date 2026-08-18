import argparse
import csv
import os

import numpy as np
import torch
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader

from unet_utils.au_pro_util import calculate_au_pro
from unet_utils.data_loader import MVTecDRAEMTestDataset_partial
from unet_utils.model_unet import DiscriminativeSubNetwork


def _safe_divide(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else float("nan")


def _safe_binary_metric(metric_fn, targets, scores):
    targets = np.asarray(targets)
    if np.unique(targets).size < 2:
        return float("nan")
    return float(metric_fn(targets, scores))


def _max_f1(targets, scores):
    targets = np.asarray(targets)
    if np.unique(targets).size < 2:
        return float("nan")
    precisions, recalls, _ = precision_recall_curve(targets, scores)
    denominator = precisions + recalls
    f1_scores = np.divide(
        2.0 * precisions * recalls,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(np.max(f1_scores))


def _mask_components(binary_mask, min_area):
    """Return 8-connected boolean components, ignoring regions below min_area."""
    labeled, component_count = label(
        np.asarray(binary_mask, dtype=np.bool_),
        structure=np.ones((3, 3), dtype=np.uint8),
    )
    components = []
    for component_id in range(1, component_count + 1):
        component = labeled == component_id
        if int(component.sum()) >= min_area:
            components.append(component)
    return components


def mask_instance_counts(gt_mask, pred_score, pred_threshold=0.5,
                         iou_threshold=0.5, min_component_area=1):
    """Match predicted/GT mask components one-to-one and return TP, FP and FN."""
    gt_components = _mask_components(gt_mask > 0.5, min_component_area)
    pred_components = _mask_components(pred_score >= pred_threshold, min_component_area)

    if not gt_components:
        return 0, len(pred_components), 0
    if not pred_components:
        return 0, 0, len(gt_components)

    ious = np.zeros((len(gt_components), len(pred_components)), dtype=np.float64)
    for gt_index, gt_component in enumerate(gt_components):
        for pred_index, pred_component in enumerate(pred_components):
            intersection = np.logical_and(gt_component, pred_component).sum()
            union = np.logical_or(gt_component, pred_component).sum()
            ious[gt_index, pred_index] = intersection / union if union else 0.0

    gt_indices, pred_indices = linear_sum_assignment(-ious)
    true_positives = sum(
        ious[gt_index, pred_index] > iou_threshold
        for gt_index, pred_index in zip(gt_indices, pred_indices)
    )
    false_positives = len(pred_components) - true_positives
    false_negatives = len(gt_components) - true_positives
    return int(true_positives), int(false_positives), int(false_negatives)


def test(obj_names, mvtec_path, checkpoint_path, gpu_id=0,
         pred_threshold=0.5, mask_iou_threshold=0.5,
         min_component_area=1, anomaly_skip_fraction=0.0,
         result_csv="result.csv"):
    device = torch.device("cuda:%d" % gpu_id if torch.cuda.is_available() else "cpu")
    result_rows = []

    for obj_name in obj_names:
        img_dim = 256
        checkpoint_file = os.path.join(checkpoint_path, obj_name + ".pckl")
        if not os.path.exists(checkpoint_file):
            print(checkpoint_file, "not exists")
            continue

        model_seg = DiscriminativeSubNetwork(in_channels=3, out_channels=2)
        model_seg.load_state_dict(torch.load(checkpoint_file, map_location=device))
        model_seg.to(device)
        model_seg.eval()

        dataset = MVTecDRAEMTestDataset_partial(
            os.path.join(mvtec_path, obj_name, "test"),
            resize_shape=[img_dim, img_dim],
            anomaly_skip_fraction=anomaly_skip_fraction,
        )
        if len(dataset) == 0:
            print(obj_name, "has no test images; skipped")
            continue
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        pixel_scores = []
        gt_pixel_scores = []
        anomaly_score_gt = []
        anomaly_score_prediction = []
        gt_masks = []
        predicted_masks = []
        total_tp = total_fp = total_fn = 0

        with torch.no_grad():
            for sample_batched in dataloader:
                image_batch = sample_batched["image"].to(device)
                image_batch = image_batch[:, [2, 1, 0], :, :]
                is_anomaly = float(sample_batched["has_anomaly"].numpy()[0, 0])
                true_mask = sample_batched["mask"].numpy()[0, 0]

                out_mask = model_seg(image_batch)
                out_mask_sm = torch.softmax(out_mask, dim=1)
                out_mask_score = out_mask_sm[0, 1].detach().cpu().numpy()
                averaged = torch.nn.functional.avg_pool2d(
                    out_mask_sm[:, 1:, :, :], 21, stride=1, padding=10
                )

                anomaly_score_gt.append(is_anomaly)
                anomaly_score_prediction.append(float(averaged.max().cpu()))
                gt_masks.append(true_mask)
                predicted_masks.append(out_mask_score)
                gt_pixel_scores.append(true_mask.reshape(-1))
                pixel_scores.append(out_mask_score.reshape(-1))

                tp, fp, fn = mask_instance_counts(
                    true_mask,
                    out_mask_score,
                    pred_threshold=pred_threshold,
                    iou_threshold=mask_iou_threshold,
                    min_component_area=min_component_area,
                )
                total_tp += tp
                total_fp += fp
                total_fn += fn

        anomaly_score_gt = np.asarray(anomaly_score_gt)
        anomaly_score_prediction = np.asarray(anomaly_score_prediction)
        total_gt_pixel_scores = np.concatenate(gt_pixel_scores).astype(np.uint8)
        total_pixel_scores = np.concatenate(pixel_scores)

        auroc_image = _safe_binary_metric(
            roc_auc_score, anomaly_score_gt, anomaly_score_prediction
        )
        ap_image = _safe_binary_metric(
            average_precision_score, anomaly_score_gt, anomaly_score_prediction
        )
        f1_image = _max_f1(anomaly_score_gt, anomaly_score_prediction)
        auroc_pixel = _safe_binary_metric(
            roc_auc_score, total_gt_pixel_scores, total_pixel_scores
        )
        ap_pixel = _safe_binary_metric(
            average_precision_score, total_gt_pixel_scores, total_pixel_scores
        )
        max_f1_pixel = _max_f1(total_gt_pixel_scores, total_pixel_scores)
        pro_pixel, _ = calculate_au_pro(gt_masks, predicted_masks)

        mask_recall = _safe_divide(total_tp, total_tp + total_fn)
        mask_precision = _safe_divide(total_tp, total_tp + total_fp)
        fp_per_image = float(total_fp) / len(dataset)

        row = {
            "Object": obj_name,
            "Images": len(dataset),
            "Mask-TP": total_tp,
            "Mask-FP": total_fp,
            "Mask-FN": total_fn,
            "Mask-Recall@IoU": mask_recall,
            "Mask-Precision@IoU": mask_precision,
            "FP/Image": fp_per_image,
            "Pred-Threshold": pred_threshold,
            "Mask-IoU-Threshold": mask_iou_threshold,
            "Min-Component-Area": min_component_area,
            "AUROC-I": auroc_image,
            "AP-I": ap_image,
            "F1max-I": f1_image,
            "AUROC-P": auroc_pixel,
            "AP-P": ap_pixel,
            "F1max-P": max_f1_pixel,
            "PRO-P": pro_pixel,
        }
        result_rows.append(row)

        print("\n" + obj_name)
        print("Mask Recall@IoU %.2f:    %.6f (%d TP / %d GT)" % (
            mask_iou_threshold, mask_recall, total_tp, total_tp + total_fn))
        print("Mask Precision@IoU %.2f: %.6f (%d TP / %d predictions)" % (
            mask_iou_threshold, mask_precision, total_tp, total_tp + total_fp))
        print("FP/Image:                %.6f (%d FP / %d images)" % (
            fp_per_image, total_fp, len(dataset)))
        print("Pixel AP:                %.6f" % ap_pixel)
        print("Pixel F1max:             %.6f" % max_f1_pixel)
        print("Pixel PRO:               %.6f" % pro_pixel)
        if np.isnan(auroc_image):
            print("Image AUROC/AP:          N/A (test set contains only one image class)")
        else:
            print("Image AUROC:             %.6f" % auroc_image)
            print("Image AP:                %.6f" % ap_image)

    if result_rows:
        result_dir = os.path.dirname(os.path.abspath(result_csv))
        os.makedirs(result_dir, exist_ok=True)
        with open(result_csv, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=list(result_rows[0].keys()))
            writer.writeheader()
            writer.writerows(result_rows)
        print("\nResults saved to:", os.path.abspath(result_csv))
    return result_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", default=0, type=int)
    parser.add_argument("--sample_name", type=str, default="all")
    parser.add_argument("--mvtec_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/localization")
    parser.add_argument("--pred_threshold", type=float, default=0.5,
                        help="Threshold used to binarize the predicted defect probability mask.")
    parser.add_argument("--mask_iou_threshold", type=float, default=0.5,
                        help="A one-to-one component match counts as TP only when mask IoU is greater than this value.")
    parser.add_argument("--min_component_area", type=int, default=1,
                        help="Ignore GT/predicted connected components smaller than this many resized pixels.")
    parser.add_argument("--anomaly_skip_fraction", type=float, default=0.0,
                        help="Optional legacy anomaly prefix fraction to skip; default evaluates all images.")
    parser.add_argument("--result_csv", type=str, default="result.csv")
    args = parser.parse_args()

    if args.sample_name == "all":
        obj_list = [
            "capsule", "bottle", "carpet", "leather", "pill", "transistor",
            "tile", "cable", "zipper", "toothbrush", "metal_nut", "hazelnut",
            "screw", "grid", "wood",
        ]
    else:
        obj_list = [args.sample_name]

    test(
        obj_list,
        args.mvtec_path,
        args.checkpoint_path,
        gpu_id=args.gpu_id,
        pred_threshold=args.pred_threshold,
        mask_iou_threshold=args.mask_iou_threshold,
        min_component_area=args.min_component_area,
        anomaly_skip_fraction=args.anomaly_skip_fraction,
        result_csv=args.result_csv,
    )

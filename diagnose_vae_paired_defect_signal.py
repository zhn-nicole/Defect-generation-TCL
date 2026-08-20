import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from diagnose_vae_defect_retention import load_vae, crop_box_from_mask
from ldm.data.personalized import _masked_structure_scores, _normalized_gray, find_best_native_patch_location


def load_rows(path):
    with open(path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ["index", "mask_area_px", "contrast_retention"]:
            row[key] = float(row[key])
    return rows


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_mask(path, shape):
    mask = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask


def vae_reconstruct(vae, images, device):
    tensor = torch.from_numpy(np.stack(images).copy()).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1.0
    with torch.inference_mode():
        reconstructed, _ = vae(tensor, sample_posterior=False)
    return ((reconstructed.cpu() + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def masked_signal_metrics(defect, normal, recon_defect, recon_normal, mask):
    original = defect.astype(np.float32) - normal.astype(np.float32)
    reconstructed = recon_defect.astype(np.float32) - recon_normal.astype(np.float32)
    original_mag = np.linalg.norm(original, axis=2)
    reconstructed_mag = np.linalg.norm(reconstructed, axis=2)
    original_values = original[mask].reshape(-1)
    reconstructed_values = reconstructed[mask].reshape(-1)
    cosine = float(np.dot(original_values, reconstructed_values) / (
        np.linalg.norm(original_values) * np.linalg.norm(reconstructed_values) + 1e-6
    ))
    amplitude = float(reconstructed_mag[mask].mean() / max(float(original_mag[mask].mean()), 1e-6))
    outside = ~mask
    return {
        "original_signal_mean": float(original_mag[mask].mean()),
        "reconstructed_signal_mean": float(reconstructed_mag[mask].mean()),
        "signal_amplitude_retention": amplitude,
        "signal_cosine_similarity": cosine,
        "alignment_error_outside_mask": float(original_mag[outside].mean()),
    }, original_mag, reconstructed_mag


def heatmap(values, mask):
    scale = max(float(np.percentile(values[mask], 95)), 1.0)
    image = np.clip(values / scale * 255, 0, 255).astype(np.uint8)
    image = cv2.applyColorMap(image, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def overlay(image, mask):
    result = image.astype(np.float32).copy()
    result[mask] = result[mask] * 0.58 + np.array([255, 32, 32], np.float32) * 0.42
    result = np.ascontiguousarray(np.clip(result, 0, 255).astype(np.uint8))
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (255, 255, 0), 2)
    return result


def align_and_color_match(reference, candidate, mask):
    """Register a candidate patch to the defect patch using only non-mask context."""
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    candidate_gray = cv2.cvtColor(candidate, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    valid = (cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            reference_gray, candidate_gray, warp, cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), valid, 5
        )
    except cv2.error:
        pass
    aligned = cv2.warpAffine(
        candidate, warp, (reference.shape[1], reference.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT
    ).astype(np.float32)
    context = ~mask
    for channel in range(3):
        source = aligned[:, :, channel][context]
        target = reference[:, :, channel].astype(np.float32)[context]
        scale = np.clip((target.std() + 1e-6) / (source.std() + 1e-6), 0.67, 1.5)
        aligned[:, :, channel] = (aligned[:, :, channel] - source.mean()) * scale + target.mean()
    aligned = np.clip(aligned, 0, 255).astype(np.uint8)
    a = reference_gray[context]
    b = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY).astype(np.float32)[context] / 255.0
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    score = float(np.mean(np.abs(a - b)))
    return aligned, score, warp


def save_panel(path, images, labels, size=256):
    canvas = Image.new("RGB", (size * len(images), size + 28), "white")
    draw = ImageDraw.Draw(canvas)
    for column, (image, label) in enumerate(zip(images, labels)):
        canvas.paste(Image.fromarray(image).resize((size, size)), (column * size, 0))
        draw.text((column * size + 4, size + 5), label, fill="black")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="vae_diagnostics_mvtecv2/pcb/GE2-C/metrics.csv")
    parser.add_argument("--normal_dir", default="data/mvtec_v2/pcb/train/good")
    parser.add_argument("--checkpoint", default="models/ldm/text2img-large/model.ckpt")
    parser.add_argument("--base", nargs="+", default=[
        "configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml",
        "configs/latent-diffusion/anomalydiffusion-4090-native.yaml",
    ])
    parser.add_argument("--output_root", default="vae_paired_diagnostics_mvtecv2")
    parser.add_argument("--num_samples", type=int, default=32)
    parser.add_argument("--retrieval_top_k", type=int, default=5)
    parser.add_argument("--placement_stride", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = load_vae(args.base, args.checkpoint, device)
    rows = sorted(load_rows(args.metrics), key=lambda row: row["contrast_retention"])[:args.num_samples]
    normal_paths = sorted(Path(args.normal_dir).glob("*.png"))
    normal_images = [load_rgb(path) for path in normal_paths]
    normal_gray = np.stack([_normalized_gray(image, 96) for image in normal_images])
    output = Path(args.output_root)
    (output / "panels").mkdir(parents=True, exist_ok=True)
    results = []

    for position, row in enumerate(rows):
        defect = load_rgb(row["image_path"])
        mask = load_mask(row["mask_path"], defect.shape[:2])
        box = crop_box_from_mask(mask, 256)
        left, top, right, bottom = box
        defect_patch = defect[top:bottom, left:right]
        mask_patch = mask[top:bottom, left:right] >= 128
        ref_gray = _normalized_gray(defect, 96)
        small_mask = cv2.resize(mask, (96, 96), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255.0
        scores = _masked_structure_scores(ref_gray, small_mask, normal_gray)
        candidates = np.argsort(scores)[:args.retrieval_top_k]
        best = None
        for candidate in candidates:
            normal_patch, moved_mask, placement_box, placement_score = find_best_native_patch_location(
                defect, normal_images[candidate], mask, patch_size=256, stride=args.placement_stride
            )
            moved_mask = moved_mask >= 128
            aligned_patch, alignment_score, warp = align_and_color_match(defect_patch, normal_patch, moved_mask)
            item = (
                alignment_score, placement_score, int(candidate), aligned_patch,
                moved_mask, placement_box, warp
            )
            if best is None or item[0] < best[0]:
                best = item
        alignment_score, placement_score, candidate, normal_patch, aligned_mask, placement_box, warp = best
        # The placement search preserves the mask position inside the patch.
        mask_patch = aligned_mask
        recon_defect, recon_normal = vae_reconstruct(vae, [defect_patch, normal_patch], device)
        metrics, original_signal, reconstructed_signal = masked_signal_metrics(
            defect_patch, normal_patch, recon_defect, recon_normal, mask_patch
        )
        result = {
            "rank": position,
            "index": int(row["index"]),
            "image_path": row["image_path"],
            "mask_path": row["mask_path"],
            "normal_path": str(normal_paths[candidate]),
            "retrieval_score": float(scores[candidate]),
            "placement_score": float(placement_score),
            "alignment_score": float(alignment_score),
            "alignment_warp": np.asarray(warp).tolist(),
            "placement_box": list(placement_box),
            "mask_area_px": int(mask_patch.sum()),
            "first_pass_contrast_retention": float(row["contrast_retention"]),
        }
        result.update(metrics)
        results.append(result)
        save_panel(
            output / "panels" / f"{position:02d}_sample_{int(row['index']):05d}.png",
            [
                overlay(defect_patch, mask_patch),
                overlay(normal_patch, mask_patch),
                recon_defect,
                recon_normal,
                heatmap(original_signal, mask_patch),
                heatmap(reconstructed_signal, mask_patch),
            ],
            ["real defect", "matched normal", "VAE defect", "VAE normal", "signal before", "signal after"],
        )
        print(f"[{position + 1}/{len(rows)}] sample={int(row['index'])} retention={metrics['signal_amplitude_retention']:.3f}")

    fields = list(results[0].keys())
    with open(output / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    summary = {"samples": len(results), "selection": "lowest first-pass contrast retention"}
    for key in [
        "signal_amplitude_retention", "signal_cosine_similarity", "alignment_error_outside_mask",
        "retrieval_score", "placement_score",
        "alignment_score",
    ]:
        values = np.asarray([row[key] for row in results], dtype=np.float64)
        summary[key] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p10": float(np.percentile(values, 10)),
            "p90": float(np.percentile(values, 90)),
        }
    with open(output / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

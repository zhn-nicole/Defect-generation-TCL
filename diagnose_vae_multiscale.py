"""Measure VAE defect retention for several physical crop sizes.

Every source crop is resized to the model's fixed 256x256 input.  The VAE
reconstruction is then resized back to source-crop resolution before metrics
are computed, so 64/128/256 results are comparable in original image pixels.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from diagnose_vae_defect_retention import load_vae, metrics_for
from ldm.data.personalized import crop_native_patch_around_mask, mask_bbox_side


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def paired_items(image_dir, mask_dir):
    images = {}
    for path in Path(image_dir).iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images[path.stem] = path
    items = []
    for mask_path in sorted(Path(mask_dir).iterdir()):
        if not mask_path.is_file() or mask_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        stem = mask_path.stem.removesuffix("_mask")
        if stem in images:
            items.append((images[stem], mask_path))
    return items


def reconstruct(vae, image, device, network_size):
    resized = cv2.resize(image, (network_size, network_size), interpolation=cv2.INTER_CUBIC)
    tensor = (
        torch.from_numpy(resized.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device)
        / 127.5 - 1.0
    )
    with torch.inference_mode():
        output, _ = vae(tensor, sample_posterior=False)
    return (
        ((output[0].cpu() + 1) * 127.5)
        .clamp(0, 255).byte().permute(1, 2, 0).numpy()
    )


def bbox_bucket(side):
    if side <= 8:
        return "01_<=8"
    if side <= 16:
        return "02_9-16"
    if side <= 32:
        return "03_17-32"
    if side <= 64:
        return "04_33-64"
    return "05_>64"


def summarize(rows):
    metric_names = [
        "mae_mask", "mae_ring", "contrast_retention", "edge_retention"
    ]
    groups = {}
    valid_rows = [row for row in rows if row["mask_coverage"] >= 0.999]
    for row in valid_rows:
        keys = [
            "all",
            f"crop_{row['crop_size']}",
            f"bbox_{row['bbox_bucket']}",
            f"crop_{row['crop_size']}__bbox_{row['bbox_bucket']}",
        ]
        for key in keys:
            groups.setdefault(key, []).append(row)
    result = {
        "samples": len({row["image_path"] for row in rows}),
        "rows": len(rows),
        "valid_full_mask_rows": len(valid_rows),
        "groups": {},
    }
    for key, group in sorted(groups.items()):
        stats = {"count": len(group)}
        for metric in metric_names:
            values = np.asarray([row[metric] for row in group], dtype=np.float64)
            stats[metric] = {
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "p10": float(np.percentile(values, 10)),
                "p90": float(np.percentile(values, 90)),
            }
        result["groups"][key] = stats
    return result


def save_panel(path, original, mask, reconstructions):
    size = 224
    columns = 1 + len(reconstructions)
    canvas = Image.new("RGB", (columns * size, size + 26), "white")
    draw = ImageDraw.Draw(canvas)
    overlay = original.astype(np.float32).copy()
    overlay[mask] = overlay[mask] * 0.6 + np.array([255, 32, 32], np.float32) * 0.4
    canvas.paste(Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).resize((size, size)), (0, 0))
    draw.text((4, size + 5), "source + mask", fill="black")
    for column, (crop_size, reconstruction) in enumerate(reconstructions, start=1):
        canvas.paste(Image.fromarray(reconstruction).resize((size, size)), (column * size, 0))
        draw.text((column * size + 4, size + 5), f"VAE crop={crop_size}", fill="black")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data_act_50x_mvtec_exact")
    parser.add_argument("--sample_name", default="pcb")
    parser.add_argument("--anomaly_name", default="GE2-C")
    parser.add_argument("--checkpoint", default="models/ldm/text2img-large/model.ckpt")
    parser.add_argument("--base", nargs="+", default=[
        "configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml",
        "configs/latent-diffusion/anomalydiffusion-4090-native.yaml",
    ])
    parser.add_argument("--crop_sizes", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--network_size", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--visual_samples", type=int, default=24)
    parser.add_argument("--output_root", default="vae_multiscale_diagnostics")
    args = parser.parse_args()

    image_dir = Path(args.data_root) / args.sample_name / "test" / args.anomaly_name
    mask_dir = Path(args.data_root) / args.sample_name / "ground_truth" / args.anomaly_name
    items = paired_items(image_dir, mask_dir)
    if args.max_samples > 0:
        items = items[:args.max_samples]
    if not items:
        raise ValueError(f"no paired images/masks under {image_dir} and {mask_dir}")

    crop_sizes = sorted(set(int(value) for value in args.crop_sizes))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = load_vae(args.base, args.checkpoint, device)
    output = Path(args.output_root) / args.sample_name / args.anomaly_name
    (output / "panels").mkdir(parents=True, exist_ok=True)
    visual_indices = set(
        np.linspace(0, len(items) - 1, min(args.visual_samples, len(items)), dtype=int).tolist()
    )
    rows = []

    for index, (image_path, mask_path) in enumerate(items):
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        side = mask_bbox_side(mask)
        total_mask_area = max(int((mask >= 127.5).sum()), 1)
        reconstructions = []
        for crop_size in crop_sizes:
            crop_image, crop_mask, box = crop_native_patch_around_mask(image, mask, crop_size)
            network_reconstruction = reconstruct(vae, crop_image, device, args.network_size)
            reconstruction = cv2.resize(
                network_reconstruction,
                (crop_size, crop_size),
                interpolation=cv2.INTER_AREA if crop_size < args.network_size else cv2.INTER_LINEAR,
            )
            binary_mask = crop_mask >= 127.5
            values = metrics_for(crop_image, reconstruction, binary_mask)
            row = {
                "index": index,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "bbox_side_px": side,
                "bbox_bucket": bbox_bucket(side),
                "crop_size": crop_size,
                "network_size": args.network_size,
                "crop_box": json.dumps(list(box)),
                "mask_coverage": float(binary_mask.sum() / total_mask_area),
            }
            row.update(values)
            rows.append(row)
            reconstructions.append((crop_size, reconstruction))
        if index in visual_indices:
            largest = crop_sizes[-1]
            source, source_mask, _ = crop_native_patch_around_mask(image, mask, largest)
            display_recons = []
            for crop_size, reconstruction in reconstructions:
                canvas = np.asarray(source).copy()
                small_source, _, small_box = crop_native_patch_around_mask(image, mask, crop_size)
                _, _, large_box = crop_native_patch_around_mask(image, mask, largest)
                left = small_box[0] - large_box[0]
                top = small_box[1] - large_box[1]
                canvas[top:top + crop_size, left:left + crop_size] = reconstruction
                display_recons.append((crop_size, canvas))
            save_panel(
                output / "panels" / f"{index:05d}.png",
                source,
                source_mask >= 127.5,
                display_recons,
            )
        print(f"[{index + 1}/{len(items)}] bbox={side}px")

    with open(output / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    summary["crop_sizes"] = crop_sizes
    summary["network_size"] = args.network_size
    summary["device"] = str(device)
    with open(output / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

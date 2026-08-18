import argparse
import csv
import json
import os
import re

import numpy as np
from PIL import Image


RESAMPLING = getattr(Image, "Resampling", Image)


def sort_key(path):
    name = os.path.basename(path)
    numbers = re.findall(r"\d+", name)
    return (int(numbers[0]) if numbers else 10**12, name)


def stem_key(filename):
    stem = os.path.splitext(os.path.basename(filename))[0]
    if stem.endswith("_mask"):
        stem = stem[:-5]
    return stem


def list_images(path):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    if not os.path.isdir(path):
        raise FileNotFoundError(path)
    return sorted(
        [
            os.path.join(path, name)
            for name in os.listdir(path)
            if os.path.splitext(name.lower())[1] in exts
        ],
        key=sort_key,
    )


def pair_images_and_masks(image_files, mask_files):
    masks_by_stem = {stem_key(path): path for path in mask_files}
    pairs = []
    for image_path in image_files:
        key = stem_key(image_path)
        if key in masks_by_stem:
            pairs.append((image_path, masks_by_stem[key]))
    if pairs:
        return pairs
    return list(zip(image_files, mask_files))


def ensure_dirs(root, names):
    for name in names:
        os.makedirs(os.path.join(root, name), exist_ok=True)


def resize_mask_to_image(mask, image):
    if mask.shape[:2] == image.shape[:2]:
        return mask
    return np.asarray(
        Image.fromarray(mask).resize((image.shape[1], image.shape[0]), resample=RESAMPLING.NEAREST)
    )


def bbox_from_mask(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def padded_bbox(box, width, height, pad):
    left, top, right, bottom = box
    return (
        max(0, left - pad),
        max(0, top - pad),
        min(width, right + pad),
        min(height, bottom + pad),
    )


def native_patch_box(box, width, height, patch_size):
    left, top, right, bottom = box
    cx = int(round((left + right) / 2))
    cy = int(round((top + bottom) / 2))
    patch_size = int(patch_size)
    if width < patch_size or height < patch_size:
        raise ValueError(f"image {width}x{height} is smaller than patch {patch_size}")
    x0 = min(max(cx - patch_size // 2, 0), width - patch_size)
    y0 = min(max(cy - patch_size // 2, 0), height - patch_size)
    return x0, y0, x0 + patch_size, y0 + patch_size


def crop(arr, box):
    left, top, right, bottom = box
    return arr[top:bottom, left:right]


def save_rgb(arr, path):
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)


def save_gray(arr, path):
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def save_rgba(rgb, alpha, path):
    rgba = np.dstack([rgb.astype(np.uint8), alpha.astype(np.uint8)])
    Image.fromarray(rgba, mode="RGBA").save(path)


def overlay_mask(image, mask, color=(255, 0, 0), alpha=0.45):
    out = image.astype(np.float32).copy()
    binary = mask > 0
    color_arr = np.asarray(color, dtype=np.float32)
    out[binary] = out[binary] * (1.0 - alpha) + color_arr * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def make_contact_sheet(image_paths, output_path, thumb=160, cols=5):
    if not image_paths:
        return
    thumbs = []
    for path in image_paths:
        im = Image.open(path).convert("RGB")
        im.thumbnail((thumb, thumb), RESAMPLING.BICUBIC)
        canvas = Image.new("RGB", (thumb, thumb), (245, 245, 245))
        canvas.paste(im, ((thumb - im.width) // 2, (thumb - im.height) // 2))
        thumbs.append(canvas)
    rows = int(np.ceil(len(thumbs) / cols))
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (255, 255, 255))
    for idx, im in enumerate(thumbs):
        sheet.paste(im, ((idx % cols) * thumb, (idx // cols) * thumb))
    sheet.save(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Extract real defect crops from MVTec-style defect images and masks."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--sample_name", default="pcb")
    parser.add_argument("--anomaly_name", default="GE2-C")
    parser.add_argument("--output_root", default="extracted_defect_visuals")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--pad", type=int, default=24)
    parser.add_argument("--max_samples", type=int, default=0, help="0 means all samples")
    parser.add_argument(
        "--mask_source",
        choices=["auto", "ground_truth", "generated_mask"],
        default="ground_truth",
        help="which masks to extract; ground_truth is recommended for inspecting training defects",
    )
    args = parser.parse_args()

    image_dir = os.path.join(args.data_root, args.sample_name, "test", args.anomaly_name)
    if args.mask_source == "generated_mask":
        mask_dir = os.path.join("generated_mask", args.sample_name, args.anomaly_name)
    elif args.mask_source == "ground_truth":
        mask_dir = os.path.join(args.data_root, args.sample_name, "ground_truth", args.anomaly_name)
    else:
        generated = os.path.join("generated_mask", args.sample_name, args.anomaly_name)
        ground_truth = os.path.join(args.data_root, args.sample_name, "ground_truth", args.anomaly_name)
        mask_dir = generated if os.path.isdir(generated) else ground_truth

    image_files = list_images(image_dir)
    mask_files = list_images(mask_dir)
    pairs = pair_images_and_masks(image_files, mask_files)
    if args.max_samples > 0:
        pairs = pairs[: args.max_samples]

    save_root = os.path.join(args.output_root, args.sample_name, args.anomaly_name)
    subdirs = [
        "context_patch",
        "native_patch_256",
        "mask_patch",
        "defect_rgba",
        "defect_on_black",
        "defect_on_white",
        "overlay",
        "full_mask",
    ]
    ensure_dirs(save_root, subdirs)

    metadata_path = os.path.join(save_root, "metadata.jsonl")
    csv_path = os.path.join(save_root, "mask_quality_summary.csv")
    contact_paths = []
    defect_contact_paths = []
    quality_rows = []
    written = 0
    with open(metadata_path, "w", encoding="utf-8") as meta:
        for idx, (image_path, mask_path) in enumerate(pairs):
            image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
            mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
            mask = resize_mask_to_image(mask, image)
            binary = (mask >= 128).astype(np.uint8) * 255
            box = bbox_from_mask(binary)
            if box is None:
                continue

            height, width = image.shape[:2]
            defect_box = padded_bbox(box, width, height, args.pad)
            patch_box = native_patch_box(box, width, height, args.patch_size)

            context_rgb = crop(image, defect_box)
            context_mask = crop(binary, defect_box)
            native_rgb = crop(image, patch_box)
            native_mask = crop(binary, patch_box)
            bbox_w = int(box[2] - box[0])
            bbox_h = int(box[3] - box[1])
            image_area = int(width * height)
            bbox_area = int(max(1, bbox_w * bbox_h))
            mask_area = int((binary > 0).sum())
            native_mask_area = int((native_mask > 0).sum())
            mask_area_ratio = mask_area / max(1, image_area)
            bbox_area_ratio = bbox_area / max(1, image_area)
            bbox_fill_ratio = mask_area / bbox_area
            native_mask_ratio = native_mask_area / max(1, args.patch_size * args.patch_size)

            defect_black = np.zeros_like(context_rgb)
            defect_white = np.full_like(context_rgb, 255)
            keep = context_mask > 0
            defect_black[keep] = context_rgb[keep]
            defect_white[keep] = context_rgb[keep]

            basename = f"{written:05d}"
            save_rgb(context_rgb, os.path.join(save_root, "context_patch", basename + ".png"))
            save_rgb(native_rgb, os.path.join(save_root, "native_patch_256", basename + ".png"))
            save_gray(context_mask, os.path.join(save_root, "mask_patch", basename + ".png"))
            save_rgba(context_rgb, context_mask, os.path.join(save_root, "defect_rgba", basename + ".png"))
            save_rgb(defect_black, os.path.join(save_root, "defect_on_black", basename + ".png"))
            save_rgb(defect_white, os.path.join(save_root, "defect_on_white", basename + ".png"))
            save_rgb(overlay_mask(image, binary), os.path.join(save_root, "overlay", basename + ".png"))
            save_gray(binary, os.path.join(save_root, "full_mask", basename + ".png"))

            contact_paths.append(os.path.join(save_root, "context_patch", basename + ".png"))
            defect_contact_paths.append(os.path.join(save_root, "defect_on_black", basename + ".png"))
            quality_rows.append(
                {
                    "index": written,
                    "image": os.path.basename(image_path),
                    "mask": os.path.basename(mask_path),
                    "image_width": int(width),
                    "image_height": int(height),
                    "bbox_width": bbox_w,
                    "bbox_height": bbox_h,
                    "mask_area_px": mask_area,
                    "mask_area_ratio": mask_area_ratio,
                    "bbox_area_ratio": bbox_area_ratio,
                    "bbox_fill_ratio": bbox_fill_ratio,
                    "native_patch_mask_ratio": native_mask_ratio,
                }
            )
            meta.write(
                json.dumps(
                    {
                        "index": written,
                        "image_path": image_path,
                        "mask_path": mask_path,
                        "bbox_xyxy": list(box),
                        "context_box_xyxy": list(defect_box),
                        "native_patch_box_xyxy": list(patch_box),
                        "mask_area_px": mask_area,
                        "mask_area_ratio": mask_area_ratio,
                        "bbox_area_ratio": bbox_area_ratio,
                        "bbox_fill_ratio": bbox_fill_ratio,
                        "native_patch_mask_ratio": native_mask_ratio,
                        "image_size_wh": [int(width), int(height)],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    if quality_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(quality_rows[0].keys()))
            writer.writeheader()
            writer.writerows(quality_rows)

    make_contact_sheet(contact_paths[:50], os.path.join(save_root, "contact_sheet_context.png"))
    make_contact_sheet(defect_contact_paths[:50], os.path.join(save_root, "contact_sheet_defect_on_black.png"))
    print(f"Extracted {written} defects to: {save_root}")
    print(f"Metadata: {metadata_path}")
    if quality_rows:
        largest = sorted(quality_rows, key=lambda row: row["native_patch_mask_ratio"], reverse=True)[:5]
        print(f"Mask quality CSV: {csv_path}")
        print("Largest native-patch mask ratios:")
        for row in largest:
            print(
                f"  {row['image']}: native={row['native_patch_mask_ratio']:.4f}, "
                f"bbox={row['bbox_width']}x{row['bbox_height']}, "
                f"image_ratio={row['mask_area_ratio']:.4f}"
            )


if __name__ == "__main__":
    main()

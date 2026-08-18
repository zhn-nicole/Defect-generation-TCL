#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export generated images and final PNG masks as LabelMe polygons."
    )
    parser.add_argument("--generation_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--label", default="ACT-C")
    parser.add_argument(
        "--annotations_only",
        action="store_true",
        help="write JSON annotations without copying generated images",
    )
    return parser.parse_args()


def numeric_key(path):
    return int(path.stem) if path.stem.isdigit() else path.stem


def main():
    args = parse_args()
    image_root = args.generation_root / "image"
    mask_root = args.generation_root / "mask"
    output_images = args.output_root / "Images"
    output_annotations = args.output_root / "Annotations"
    if not args.annotations_only:
        output_images.mkdir(parents=True, exist_ok=True)
    output_annotations.mkdir(parents=True, exist_ok=True)

    image_files = sorted(image_root.glob("*.png"), key=numeric_key)
    mask_by_stem = {path.stem: path for path in mask_root.glob("*.png")}
    image_stems = {path.stem for path in image_files}
    mask_stems = set(mask_by_stem)
    if not image_files or image_stems != mask_stems:
        raise ValueError(
            f"Image/mask pairing mismatch: images={len(image_files)}, masks={len(mask_by_stem)}, "
            f"images_without_masks={sorted(image_stems - mask_stems)[:10]}, "
            f"masks_without_images={sorted(mask_stems - image_stems)[:10]}"
        )

    report = {
        "images": 0,
        "annotations": 0,
        "empty_masks": [],
        "size_mismatches": [],
        "hole_masks": [],
        "iou_below_0_995": [],
        "min_rasterized_iou": 1.0,
    }

    for image_path in image_files:
        mask_path = mask_by_stem.get(image_path.stem)
        if mask_path is None:
            raise ValueError(f"Missing mask for {image_path.name}")

        with Image.open(image_path) as image:
            width, height = image.size
        mask = np.asarray(Image.open(mask_path).convert("L"))
        if (mask.shape[1], mask.shape[0]) != (width, height):
            report["size_mismatches"].append(image_path.name)
            continue
        binary = (mask >= 127).astype(np.uint8)
        if not binary.any():
            report["empty_masks"].append(image_path.name)
            continue

        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )
        hierarchy = hierarchy[0] if hierarchy is not None else []
        external = [
            contour
            for contour, relation in zip(contours, hierarchy)
            if relation[3] < 0 and len(contour) >= 3
        ]
        hole_count = sum(1 for relation in hierarchy if relation[3] >= 0)
        if hole_count:
            report["hole_masks"].append(
                {"file": mask_path.name, "hole_count": int(hole_count)}
            )

        shapes = []
        rasterized = np.zeros_like(binary)
        for contour in external:
            points = contour[:, 0, :].astype(float).tolist()
            if len(points) < 3:
                continue
            shapes.append(
                {
                    "label": args.label,
                    "points": points,
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                }
            )
            cv2.fillPoly(rasterized, [contour], 1)

        intersection = int(np.logical_and(binary, rasterized).sum())
        union = int(np.logical_or(binary, rasterized).sum())
        iou = intersection / union if union else 0.0
        report["min_rasterized_iou"] = min(report["min_rasterized_iou"], iou)
        if iou < 0.995:
            report["iou_below_0_995"].append(
                {"file": mask_path.name, "iou": iou}
            )

        annotation = {
            "version": "1.0.0",
            "flags": {},
            "shapes": shapes,
            "imagePath": image_path.name,
            "imageData": None,
            "imageHeight": height,
            "imageWidth": width,
            "label": None,
        }
        if not args.annotations_only:
            shutil.copy2(image_path, output_images / image_path.name)
        (output_annotations / f"{image_path.stem}.json").write_text(
            json.dumps(annotation, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report["images"] += 1
        report["annotations"] += 1

    (args.output_root / "export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

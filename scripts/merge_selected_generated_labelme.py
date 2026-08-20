#!/usr/bin/env python3
"""Merge screened generation batches into one LabelMe training dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Batch:
    prefix: str
    selection_dir: Path
    generation_dir: Path


DEFAULT_SELECTION_ROOT = Path("0801-all-generation")
DEFAULT_BATCHES = (
    (
        "0801",
        "0801-1/Images",
        "generated_d_rgb_controlnet_1800_1500/round_02_seed43/pcb/GE2-C",
    ),
    (
        "0802",
        "0801-2/Images",
        "generated_d_rgb_controlnet_1800_diverse1500_seed43/batch_02_seed43/pcb/GE2-C",
    ),
    (
        "0803",
        "0801-3",
        "generated_d_rgb_controlnet_1800_diverse1500_seed43/batch_03_seed43/pcb/GE2-C",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use screened image-mask filenames to retrieve generated images and "
            "masks, then export one uniquely named LabelMe dataset."
        )
    )
    parser.add_argument(
        "--selection-root", type=Path, default=DEFAULT_SELECTION_ROOT
    )
    parser.add_argument("--label", default="ACT-C")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Create Images/ and Annotations/. Otherwise only validate inputs.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def output_stem(prefix: str, source_stem: str) -> str:
    if source_stem.isdigit():
        return f"{prefix}_{int(source_stem):06d}"
    return f"{prefix}_{source_stem}"


def mask_to_shapes(binary: np.ndarray, label: str) -> tuple[list[dict], int, float]:
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    hierarchy = hierarchy[0] if hierarchy is not None else []
    shapes = []
    rasterized = np.zeros_like(binary)
    hole_count = 0
    for contour, relation in zip(contours, hierarchy):
        if relation[3] >= 0:
            hole_count += 1
            continue
        if len(contour) < 3:
            continue
        points = contour[:, 0, :].astype(float).tolist()
        shapes.append(
            {
                "label": label,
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
    return shapes, hole_count, iou


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    selection_root = (project_root / args.selection_root).resolve()
    output_images = selection_root / "Images"
    output_annotations = selection_root / "Annotations"
    manifest_path = selection_root / "merge_manifest.json"

    batches = [
        Batch(
            prefix,
            selection_root / selection_relative,
            project_root / generation_relative,
        )
        for prefix, selection_relative, generation_relative in DEFAULT_BATCHES
    ]

    records = []
    output_names = set()
    for batch in batches:
        if not batch.selection_dir.is_dir():
            raise FileNotFoundError(batch.selection_dir)
        selected = sorted(
            batch.selection_dir.glob("*.png"),
            key=lambda path: int(path.stem) if path.stem.isdigit() else path.stem,
        )
        for preview_path in selected:
            stem = output_stem(batch.prefix, preview_path.stem)
            if stem in output_names:
                raise ValueError(f"Duplicate output name: {stem}")
            output_names.add(stem)

            image_path = batch.generation_dir / "image" / preview_path.name
            mask_path = batch.generation_dir / "mask" / preview_path.name
            source_preview = batch.generation_dir / "image-mask" / preview_path.name
            for required in (image_path, mask_path, source_preview):
                if not required.is_file():
                    raise FileNotFoundError(required)
            if sha256(preview_path) != sha256(source_preview):
                raise ValueError(
                    f"Screened preview does not match its expected batch source: "
                    f"{preview_path}"
                )

            with Image.open(image_path) as image:
                width, height = image.size
                image.verify()
            with Image.open(mask_path) as mask_image:
                mask = np.asarray(mask_image.convert("L"))
            if mask.shape != (height, width):
                raise ValueError(
                    f"Image/mask size mismatch for {batch.prefix}:{preview_path.name}"
                )
            binary = (mask >= 127).astype(np.uint8)
            if not binary.any():
                raise ValueError(f"Empty mask: {mask_path}")
            shapes, hole_count, rasterized_iou = mask_to_shapes(binary, args.label)
            if not shapes:
                raise ValueError(f"Mask produced no valid polygon: {mask_path}")

            records.append(
                {
                    "batch": batch.prefix,
                    "source_index": preview_path.stem,
                    "output_stem": stem,
                    "screened_preview": str(preview_path.relative_to(project_root)),
                    "generated_image": str(image_path.relative_to(project_root)),
                    "generated_mask": str(mask_path.relative_to(project_root)),
                    "width": width,
                    "height": height,
                    "shapes": shapes,
                    "shape_count": len(shapes),
                    "hole_count": hole_count,
                    "rasterized_iou": rasterized_iou,
                }
            )

    counts = {batch.prefix: 0 for batch in batches}
    for record in records:
        counts[record["batch"]] += 1
    min_iou = min(record["rasterized_iou"] for record in records)
    holes = sum(record["hole_count"] for record in records)
    print(f"Validated selected samples: {len(records)}")
    print(f"Batch counts: {counts}")
    print(f"Unique output names: {len(output_names)}")
    print(f"Minimum mask-to-polygon IoU: {min_iou:.6f}")
    print(f"Mask holes not representable by LabelMe polygons: {holes}")

    if not args.apply:
        print("Dry run only; add --apply to create the merged dataset.")
        return
    for directory in (output_images, output_annotations):
        if directory.exists() and any(directory.iterdir()):
            raise RuntimeError(f"Refusing to overwrite non-empty directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        raise RuntimeError(f"Refusing to overwrite manifest: {manifest_path}")

    manifest_records = []
    for record in records:
        stem = record["output_stem"]
        source_image = project_root / record["generated_image"]
        destination_image = output_images / f"{stem}.png"
        link_or_copy(source_image, destination_image)
        annotation = {
            "version": "1.0.0",
            "flags": {},
            "shapes": record["shapes"],
            "imagePath": destination_image.name,
            "imageData": None,
            "imageHeight": record["height"],
            "imageWidth": record["width"],
            "label": None,
        }
        (output_annotations / f"{stem}.json").write_text(
            json.dumps(annotation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest_records.append(
            {key: value for key, value in record.items() if key != "shapes"}
        )

    manifest_path.write_text(
        json.dumps(
            {
                "count": len(manifest_records),
                "label": args.label,
                "batch_counts": counts,
                "samples": manifest_records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Created merged dataset: {selection_root}")


if __name__ == "__main__":
    main()

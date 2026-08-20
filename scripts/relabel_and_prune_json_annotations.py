#!/usr/bin/env python3
"""Relabel JSON shapes and remove annotations without a matching image."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


DEFAULT_DATASET = "T4-defect-generation-D缺陷-400张_20260731144720"
IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Set every shapes[*].label in matched JSON annotations to one label "
            "and delete JSON files that have no same-stem image."
        )
    )
    parser.add_argument(
        "dataset_root",
        nargs="?",
        default=DEFAULT_DATASET,
        help=f"Dataset directory (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--label",
        default="ACT-C",
        help="Replacement shape label (default: ACT-C)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply changes. Without this flag, only print a dry-run summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    image_dir = dataset_root / "Images"
    annotation_dir = dataset_root / "Annotations"

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not annotation_dir.is_dir():
        raise FileNotFoundError(f"Annotation directory not found: {annotation_dir}")

    image_stems = {
        path.stem
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    annotation_paths = sorted(annotation_dir.glob("*.json"))

    matched = []
    unmatched = []
    shape_count = 0
    changed_shape_count = 0

    # Parse and validate every retained annotation before changing any file.
    for annotation_path in annotation_paths:
        if annotation_path.stem not in image_stems:
            unmatched.append(annotation_path)
            continue

        try:
            annotation = json.loads(
                annotation_path.read_text(encoding="utf-8-sig")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Cannot parse retained annotation {annotation_path}: {error}"
            ) from error

        shapes = annotation.get("shapes")
        if not isinstance(shapes, list):
            raise ValueError(
                f"Expected a list at shapes in retained annotation: "
                f"{annotation_path}"
            )
        for shape in shapes:
            if not isinstance(shape, dict):
                raise ValueError(
                    f"Expected every shapes item to be an object: {annotation_path}"
                )
            shape_count += 1
            if shape.get("label") != args.label:
                changed_shape_count += 1
            shape["label"] = args.label
        matched.append((annotation_path, annotation))

    print(f"Dataset: {dataset_root}")
    print(f"Images: {len(image_stems)}")
    print(f"JSON annotations: {len(annotation_paths)}")
    print(f"Matched JSON files to retain: {len(matched)}")
    print(f"Unmatched JSON files to delete: {len(unmatched)}")
    print(f"Shapes relabeled to {args.label!r}: {changed_shape_count}/{shape_count}")

    if not args.apply:
        print("Dry run only; add --apply to modify files.")
        return

    for annotation_path, annotation in matched:
        temporary_path = annotation_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(annotation, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(temporary_path, annotation_path)

    for annotation_path in unmatched:
        annotation_path.unlink()

    print(
        f"Applied: updated {len(matched)} JSON files and deleted "
        f"{len(unmatched)} unmatched JSON files."
    )


if __name__ == "__main__":
    main()

"""Convert direct Images/Annotations LabelMe datasets to MVTec layout.

This converter is intended for defect-only datasets laid out as either:

    <source>/Images/*
    <source>/Annotations/*.json

or, for normal images, a directory containing image files directly.  Source
polygon labels can be mapped to a different MVTec anomaly directory name; for
example, source label ``OK`` can be treated as output anomaly ``ACT-C``.
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def image_directory(root: Path) -> Path:
    nested = root / "Images"
    return nested if nested.is_dir() else root


def collect_images(root: Path):
    directory = image_directory(root)
    images = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.stem in images:
            raise RuntimeError(
                f"Duplicate image stem {path.stem!r}: {images[path.stem]} and {path}"
            )
        images[path.stem] = path
    if not images:
        raise RuntimeError(f"No supported images found in {directory}")
    return images


def collect_annotations(root: Path):
    directory = root / "Annotations"
    if not directory.is_dir():
        raise FileNotFoundError(f"Annotation directory not found: {directory}")
    annotations = {path.stem: path for path in sorted(directory.glob("*.json"))}
    if not annotations:
        raise RuntimeError(f"No JSON annotations found in {directory}")
    return annotations


def load_and_validate_pairs(source_root: Path, accepted_labels):
    images = collect_images(source_root)
    annotations = collect_annotations(source_root)
    if images.keys() != annotations.keys():
        missing_json = sorted(images.keys() - annotations.keys())
        missing_image = sorted(annotations.keys() - images.keys())
        raise RuntimeError(
            "Image/JSON mismatch: "
            f"missing_json={missing_json[:20]}, missing_image={missing_image[:20]}"
        )

    accepted = {label.casefold() for label in accepted_labels}
    pairs = []
    label_counts = Counter()
    for stem in sorted(images):
        annotation_path = annotations[stem]
        with annotation_path.open("r", encoding="utf-8") as handle:
            annotation = json.load(handle)
        shapes = annotation.get("shapes") or []
        if not shapes:
            raise ValueError(f"Defect annotation contains no shapes: {annotation_path}")
        for shape in shapes:
            label = str(shape.get("label", ""))
            shape_type = shape.get("shape_type", "polygon")
            points = shape.get("points") or []
            label_counts[label] += 1
            if label.casefold() not in accepted:
                raise ValueError(
                    f"Unexpected label {label!r} in {annotation_path}; "
                    f"accepted labels are {sorted(accepted_labels)}"
                )
            if shape_type != "polygon" or len(points) < 3:
                raise ValueError(
                    f"Unsupported shape in {annotation_path}: "
                    f"type={shape_type!r}, points={len(points)}"
                )
        pairs.append((stem, images[stem], annotation_path, annotation))
    return pairs, label_counts


def polygon_mask(annotation, image_size):
    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)
    for shape in annotation["shapes"]:
        draw.polygon(
            [(float(x), float(y)) for x, y in shape["points"]],
            fill=255,
        )
    if mask.getbbox() is None:
        raise ValueError("Generated mask is empty")
    return mask


def copy_with_number(source: Path, destination_dir: Path, index: int):
    suffix = source.suffix.lower()
    destination = destination_dir / f"{index:06d}{suffix}"
    shutil.copy2(source, destination)
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", type=Path, required=True)
    parser.add_argument("--normal_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--category", default="pcb")
    parser.add_argument("--anomaly", default="ACT-C")
    parser.add_argument(
        "--source_label",
        action="append",
        required=True,
        help=(
            "Accepted LabelMe polygon label; repeat for multiple source labels. "
            "For ACT-C output, accepting OK also automatically accepts ACT-C."
        ),
    )
    args = parser.parse_args()

    accepted_source_labels = list(args.source_label)
    accepted_casefold = {label.casefold() for label in accepted_source_labels}
    # The ABCD source dataset uses both OK and ACT-C for polygons that represent
    # the same ACT-C anomaly concept.  Preserve strict validation while making
    # that project-specific alias explicit and reproducible.
    if args.anomaly.casefold() == "act-c" and "ok" in accepted_casefold:
        if "act-c" not in accepted_casefold:
            accepted_source_labels.append("ACT-C")

    output = args.output_root / args.category
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}. Remove it explicitly before rebuilding."
        )

    # Validate all inputs before creating any output directory.
    defect_pairs, label_counts = load_and_validate_pairs(
        args.source_root, accepted_source_labels
    )
    normal_images = collect_images(args.normal_root)

    normal_dir = output / "train" / "good"
    anomaly_dir = output / "test" / args.anomaly
    mask_dir = output / "ground_truth" / args.anomaly
    for directory in (normal_dir, anomaly_dir, mask_dir):
        directory.mkdir(parents=True, exist_ok=False)

    manifest = {
        "category": args.category,
        "anomaly": args.anomaly,
        "source_root": args.source_root.as_posix(),
        "normal_root": args.normal_root.as_posix(),
        "accepted_source_labels": accepted_source_labels,
        "source_label_counts": dict(label_counts),
        "normal": [],
        "defect": [],
    }

    for index, (stem, source_path) in enumerate(sorted(normal_images.items())):
        destination = copy_with_number(source_path, normal_dir, index)
        manifest["normal"].append(
            {
                "output": destination.relative_to(output).as_posix(),
                "source_image": source_path.as_posix(),
                "source_stem": stem,
            }
        )

    for index, (stem, source_path, annotation_path, annotation) in enumerate(
        defect_pairs
    ):
        destination = copy_with_number(source_path, anomaly_dir, index)
        with Image.open(source_path) as image:
            actual_size = image.size
            declared_size = (
                annotation.get("imageWidth"),
                annotation.get("imageHeight"),
            )
            if all(declared_size) and tuple(declared_size) != actual_size:
                raise ValueError(
                    f"Image/JSON size mismatch for {source_path}: "
                    f"image={actual_size}, json={declared_size}"
                )
            mask = polygon_mask(annotation, actual_size)
            mask_name = f"{index:06d}_mask.png"
            mask.save(mask_dir / mask_name, format="PNG")
        manifest["defect"].append(
            {
                "output_image": destination.relative_to(output).as_posix(),
                "output_mask": f"ground_truth/{args.anomaly}/{mask_name}",
                "source_image": source_path.as_posix(),
                "source_annotation": annotation_path.as_posix(),
                "source_stem": stem,
            }
        )

    with (output / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print(f"Created: {output}")
    print(f"Normal images: {len(normal_images)}")
    print(f"Defect images/masks: {len(defect_pairs)}")
    print(f"Source labels: {dict(label_counts)} -> {args.anomaly}")


if __name__ == "__main__":
    main()

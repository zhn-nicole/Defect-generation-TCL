"""Prepare the ABC + 0803-200Images segmentation experiment.

The existing exp1 ABC split is reused verbatim so that the only experimental
difference is the additional 0803 generated set. LabelMe polygons are
rasterized into binary PNG masks, and the 0803 samples are split 80/20 with a
fixed seed. Files are hard-linked by default to avoid copying large images.
"""

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
NEW_CATEGORY = "D_0803_generated"


def image_map(directory):
    files = [
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    by_stem = {path.stem: path for path in files}
    if len(by_stem) != len(files):
        raise ValueError("Duplicate image stems in %s" % directory)
    return by_stem


def annotation_map(directory):
    files = sorted(path for path in directory.iterdir() if path.suffix.lower() == ".json")
    by_stem = {path.stem: path for path in files}
    if len(by_stem) != len(files):
        raise ValueError("Duplicate annotation stems in %s" % directory)
    return by_stem


def validate_0803(source_root, accepted_label):
    image_dir = source_root / "Images"
    annotation_dir = source_root / "Annotations"
    if not image_dir.is_dir() or not annotation_dir.is_dir():
        raise FileNotFoundError(
            "0803 source must contain Images/ and Annotations/: %s" % source_root
        )

    images = image_map(image_dir)
    annotations = annotation_map(annotation_dir)
    missing_annotations = sorted(set(images) - set(annotations))
    missing_images = sorted(set(annotations) - set(images))
    if missing_annotations or missing_images:
        raise ValueError(
            "Unpaired 0803 files: missing_annotations=%s missing_images=%s"
            % (missing_annotations[:10], missing_images[:10])
        )
    if not images:
        raise ValueError("No 0803 images found in %s" % image_dir)

    records = {}
    labels = Counter()
    shape_types = Counter()
    errors = []
    for stem in sorted(images):
        annotation_path = annotations[stem]
        try:
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append("Invalid JSON %s: %s" % (annotation_path.name, exc))
            continue

        try:
            declared_size = (
                int(annotation["imageWidth"]),
                int(annotation["imageHeight"]),
            )
        except (KeyError, TypeError, ValueError):
            errors.append("Invalid imageWidth/imageHeight in %s" % annotation_path.name)
            continue

        try:
            with Image.open(images[stem]) as image:
                actual_size = image.size
        except Exception as exc:
            errors.append("Cannot read image %s: %s" % (images[stem].name, exc))
            continue
        if actual_size != declared_size:
            errors.append(
                "Size mismatch for %s: image=%s JSON=%s"
                % (stem, actual_size, declared_size)
            )

        shapes = annotation.get("shapes") or []
        if not shapes:
            errors.append("No shapes in %s" % annotation_path.name)
            continue

        polygons = []
        for shape_index, shape in enumerate(shapes):
            label = str(shape.get("label", ""))
            shape_type = str(shape.get("shape_type", "polygon"))
            labels[label] += 1
            shape_types[shape_type] += 1
            if label != accepted_label:
                errors.append(
                    "Unexpected label %r in %s (expected %r)"
                    % (label, annotation_path.name, accepted_label)
                )
            if shape_type != "polygon":
                errors.append(
                    "Unsupported shape_type %r in %s"
                    % (shape_type, annotation_path.name)
                )

            points = shape.get("points") or []
            if len(points) < 3:
                errors.append(
                    "Shape %d has fewer than 3 points in %s"
                    % (shape_index, annotation_path.name)
                )
                continue
            polygon = []
            for point in points:
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    errors.append("Invalid point in %s" % annotation_path.name)
                    continue
                try:
                    x, y = float(point[0]), float(point[1])
                except (TypeError, ValueError):
                    errors.append("Non-numeric point in %s" % annotation_path.name)
                    continue
                if not (0 <= x < actual_size[0] and 0 <= y < actual_size[1]):
                    errors.append(
                        "Out-of-bounds point (%s, %s) in %s"
                        % (x, y, annotation_path.name)
                    )
                polygon.append((x, y))
            if len(polygon) >= 3:
                polygons.append(polygon)

        records[stem] = {
            "image": images[stem],
            "annotation": annotation_path,
            "size": actual_size,
            "polygons": polygons,
        }

    if errors:
        preview = "\n".join("- " + error for error in errors[:30])
        if len(errors) > 30:
            preview += "\n- ... and %d more" % (len(errors) - 30)
        raise ValueError("0803 validation failed:\n" + preview)
    return records, labels, shape_types


def place_file(source, destination, file_mode, counters):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if file_mode == "hardlink":
        os.link(source, destination)
        counters["hardlink"] += 1
    else:
        shutil.copy2(source, destination)
        counters["copy"] += 1


def clone_base_split(base_split, staging, file_mode, counters):
    required = [
        base_split / "generated" / "pcb" / category
        for category in ("A", "B", "C")
    ] + [base_split / "mvtec" / "pcb"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing exp1 base split paths:\n" + "\n".join(missing))

    for source in sorted(path for path in base_split.rglob("*") if path.is_file()):
        if source.name == "split_summary.json":
            continue
        destination = staging / source.relative_to(base_split)
        place_file(source, destination, file_mode, counters)


def save_mask(record, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    mask = Image.new("L", record["size"], 0)
    draw = ImageDraw.Draw(mask)
    for polygon in record["polygons"]:
        draw.polygon(polygon, fill=255)
    if mask.getbbox() is None:
        raise ValueError("Rasterized mask is empty: %s" % record["annotation"])
    mask.save(destination, format="PNG", optimize=False)


def prepare(
    source_root,
    base_split,
    output,
    accepted_label,
    new_category,
    seed,
    val_ratio,
    file_mode,
):
    if not new_category or Path(new_category).name != new_category:
        raise ValueError("new_category must be a single non-empty directory name")
    if output.exists():
        raise FileExistsError("Refusing to overwrite existing output: %s" % output)
    staging = output.parent / (".%s.tmp-%d" % (output.name, os.getpid()))
    if staging.exists():
        raise FileExistsError("Temporary output already exists: %s" % staging)

    records, labels, shape_types = validate_0803(source_root, accepted_label)
    stems = sorted(records)
    shuffled = list(stems)
    random.Random(seed).shuffle(shuffled)
    val_count = int(round(len(shuffled) * val_ratio))
    if val_count <= 0 or val_count >= len(shuffled):
        raise ValueError("val_ratio produces an empty train or validation split")
    val_stems = set(shuffled[:val_count])
    train_stems = [stem for stem in stems if stem not in val_stems]
    ordered_val_stems = [stem for stem in stems if stem in val_stems]

    counters = Counter()
    manifest_rows = []
    try:
        staging.mkdir(parents=True)
        clone_base_split(base_split, staging, file_mode, counters)

        train_root = staging / "generated" / "pcb" / new_category
        val_image_root = staging / "mvtec" / "pcb" / "test" / "ACT-C"
        val_mask_root = staging / "mvtec" / "pcb" / "ground_truth" / "ACT-C"

        for split, split_stems in (("train", train_stems), ("val", ordered_val_stems)):
            for stem in split_stems:
                record = records[stem]
                if split == "train":
                    image_destination = train_root / "image" / record["image"].name
                    mask_destination = train_root / "mask" / (stem + ".png")
                else:
                    output_stem = new_category + "__" + stem
                    image_destination = val_image_root / (output_stem + record["image"].suffix.lower())
                    mask_destination = val_mask_root / (output_stem + "_mask.png")

                place_file(record["image"], image_destination, file_mode, counters)
                save_mask(record, mask_destination)
                counters["mask_png"] += 1
                manifest_rows.append(
                    {
                        "stem": stem,
                        "split": split,
                        "source_image": str(record["image"].resolve()),
                        "source_annotation": str(record["annotation"].resolve()),
                        "output_image": str(image_destination.relative_to(staging)),
                        "output_mask": str(mask_destination.relative_to(staging)),
                        "shape_count": len(record["polygons"]),
                    }
                )

        manifest_path = staging / "generated_manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
            writer.writeheader()
            writer.writerows(manifest_rows)

        base_summary = json.loads(
            (base_split / "split_summary.json").read_text(encoding="utf-8")
        )
        categories = dict(base_summary["categories"])
        categories[new_category] = {
            "total": len(stems),
            "train": len(train_stems),
            "val": len(ordered_val_stems),
        }
        summary = {
            "seed": seed,
            "val_ratio": val_ratio,
            "base_split": str(base_split.resolve()),
            "source_generated": str(source_root.resolve()),
            "accepted_label": accepted_label,
            "generated_category": new_category,
            "normal": base_summary["normal"],
            "categories": categories,
            "generated_shape_count": sum(len(records[stem]["polygons"]) for stem in stems),
            "generated_label_counts": dict(sorted(labels.items())),
            "generated_shape_types": dict(sorted(shape_types.items())),
            "file_operations": dict(sorted(counters.items())),
        }
        (staging / "split_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        staging.rename(output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Prepared experiment:", output)


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source_root", type=Path,
        default=project_root / "0803-200Images",
        help="Directory containing Images/ and Annotations/.",
    )
    parser.add_argument(
        "--base_split", type=Path,
        default=project_root / "data" / "segmentation" / "splits" / "exp1_ABC_seed42",
        help="Existing ABC split to reuse verbatim.",
    )
    parser.add_argument(
        "--output", type=Path,
        default=(project_root / "data" / "segmentation" / "splits"
                 / "exp4_ABC_0803_seed42"),
    )
    parser.add_argument("--accepted_label", default="ACT-C")
    parser.add_argument(
        "--new_category",
        default=NEW_CATEGORY,
        help="Category directory name added under generated/pcb.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument(
        "--file_mode", choices=("hardlink", "copy"), default="hardlink",
        help="Use hard links by default to avoid duplicating large image files.",
    )
    args = parser.parse_args()
    prepare(
        args.source_root.resolve(),
        args.base_split.resolve(),
        args.output.resolve(),
        args.accepted_label,
        args.new_category,
        args.seed,
        args.val_ratio,
        args.file_mode,
    )


if __name__ == "__main__":
    main()

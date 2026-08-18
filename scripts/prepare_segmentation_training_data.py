"""Prepare uploaded PCB data for the downstream localization/segmentation model.

The script preserves the uploaded source directories. It validates the complete
LabelMe dataset before creating output, copies RGB images without recompression,
and rasterizes ACT-C polygons into lossless binary PNG masks.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_files(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_sources(normal_root, defect_root, accepted_label):
    annotation_root = defect_root / "Annotations"
    defect_image_root = defect_root / "Images"
    if not normal_root.is_dir():
        raise FileNotFoundError("Normal-image directory not found: %s" % normal_root)
    if not annotation_root.is_dir() or not defect_image_root.is_dir():
        raise FileNotFoundError(
            "Defect source must contain Images/ and Annotations/: %s" % defect_root
        )

    normals = image_files(normal_root)
    defect_images = image_files(defect_image_root)
    annotations = sorted(annotation_root.glob("*.json"))
    image_by_stem = {path.stem: path for path in defect_images}
    annotation_by_stem = {path.stem: path for path in annotations}
    errors = []

    if not normals:
        errors.append("No normal images found")
    if len(image_by_stem) != len(defect_images):
        errors.append("Duplicate defect image stems found")
    if len(annotation_by_stem) != len(annotations):
        errors.append("Duplicate annotation stems found")

    missing_images = sorted(set(annotation_by_stem) - set(image_by_stem))
    missing_annotations = sorted(set(image_by_stem) - set(annotation_by_stem))
    if missing_images:
        errors.append("Annotations without images: %s" % missing_images[:10])
    if missing_annotations:
        errors.append("Images without annotations: %s" % missing_annotations[:10])

    records = []
    label_counts = {}
    shape_count = 0
    for stem in sorted(set(image_by_stem) & set(annotation_by_stem)):
        annotation_path = annotation_by_stem[stem]
        try:
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append("Invalid JSON %s: %s" % (annotation_path.name, exc))
            continue

        shapes = annotation.get("shapes") or []
        if not shapes:
            errors.append("No shapes in %s" % annotation_path.name)
            continue

        try:
            declared_size = (int(annotation["imageWidth"]), int(annotation["imageHeight"]))
        except (KeyError, TypeError, ValueError):
            errors.append("Invalid imageWidth/imageHeight in %s" % annotation_path.name)
            continue

        try:
            with Image.open(image_by_stem[stem]) as image:
                actual_size = image.size
        except Exception as exc:
            errors.append("Cannot read image %s: %s" % (image_by_stem[stem].name, exc))
            continue
        if actual_size != declared_size:
            errors.append(
                "Size mismatch for %s: image=%s JSON=%s"
                % (stem, actual_size, declared_size)
            )

        polygons = []
        for shape_index, shape in enumerate(shapes):
            label = str(shape.get("label", ""))
            label_counts[label] = label_counts.get(label, 0) + 1
            if label != accepted_label:
                errors.append(
                    "Unexpected label %r in %s (expected %r)"
                    % (label, annotation_path.name, accepted_label)
                )
            if shape.get("shape_type", "polygon") != "polygon":
                errors.append(
                    "Unsupported shape_type %r in %s"
                    % (shape.get("shape_type"), annotation_path.name)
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
                x, y = float(point[0]), float(point[1])
                if not (0 <= x < actual_size[0] and 0 <= y < actual_size[1]):
                    errors.append(
                        "Out-of-bounds point (%s, %s) in %s"
                        % (x, y, annotation_path.name)
                    )
                polygon.append((x, y))
            polygons.append(polygon)
            shape_count += 1

        records.append(
            {
                "stem": stem,
                "image": image_by_stem[stem],
                "annotation": annotation_path,
                "size": actual_size,
                "polygons": polygons,
            }
        )

    if errors:
        preview = "\n".join("- " + error for error in errors[:30])
        if len(errors) > 30:
            preview += "\n- ... and %d more" % (len(errors) - 30)
        raise ValueError("Source validation failed:\n" + preview)
    return normals, records, label_counts, shape_count


def ensure_new(paths):
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing prepared output:\n" + "\n".join(existing)
        )


def prepare(normal_root, defect_root, output_root, accepted_label,
            copy_normal_images=True, copy_defect_images=True):
    normals, records, label_counts, shape_count = validate_sources(
        normal_root, defect_root, accepted_label
    )

    normal_output = output_root / "common" / "pcb" / "train" / "good"
    defect_output = output_root / "exp3_ABC_Dreal" / "pcb" / "D_real"
    image_output = defect_output / "image"
    mask_output = defect_output / "mask"
    ensure_new([output_root / "common", output_root / "exp3_ABC_Dreal"])

    normal_output.mkdir(parents=True)
    image_output.mkdir(parents=True)
    mask_output.mkdir(parents=True)

    normal_manifest = []
    for source in normals:
        destination = normal_output / source.name
        if copy_normal_images:
            shutil.copy2(source, destination)
        normal_manifest.append((destination.name, str(source.resolve())))

    defect_manifest = []
    for record in records:
        source = record["image"]
        image_destination = image_output / source.name
        mask_destination = mask_output / (record["stem"] + ".png")
        if copy_defect_images:
            shutil.copy2(source, image_destination)

        mask = Image.new("L", record["size"], 0)
        draw = ImageDraw.Draw(mask)
        for polygon in record["polygons"]:
            draw.polygon(polygon, fill=255)
        if mask.getbbox() is None:
            raise ValueError("Rasterized mask is empty: %s" % record["annotation"])
        mask.save(mask_destination, format="PNG", optimize=False)
        defect_manifest.append(
            (
                record["stem"],
                image_destination.name,
                mask_destination.name,
                str(source.resolve()),
                str(record["annotation"].resolve()),
                len(record["polygons"]),
            )
        )

    with (normal_output.parent / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_name", "source_path"])
        writer.writerows(normal_manifest)
    with (defect_output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["sample_id", "image_name", "mask_name", "source_image", "source_annotation", "shape_count"]
        )
        writer.writerows(defect_manifest)

    summary = {
        "normal_images": len(normals),
        "defect_images": len(records),
        "defect_masks": len(records),
        "polygon_count": shape_count,
        "label_counts": label_counts,
        "accepted_label": accepted_label,
        "normal_images_copied": copy_normal_images,
        "defect_images_copied": copy_defect_images,
        "normal_output": str(normal_output),
        "defect_output": str(defect_output),
    }
    summary_path = output_root / "prepare_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal_root", type=Path, required=True)
    parser.add_argument("--defect_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--accepted_label", default="ACT-C")
    parser.add_argument(
        "--skip_normal_copy", action="store_true",
        help="Create the normal output directory/manifest but let the user copy normal images.",
    )
    parser.add_argument(
        "--skip_defect_copy", action="store_true",
        help="Create masks and the defect image directory but let the user copy defect images.",
    )
    args = parser.parse_args()
    prepare(
        args.normal_root.resolve(),
        args.defect_root.resolve(),
        args.output_root.resolve(),
        args.accepted_label,
        copy_normal_images=not args.skip_normal_copy,
        copy_defect_images=not args.skip_defect_copy,
    )


if __name__ == "__main__":
    main()

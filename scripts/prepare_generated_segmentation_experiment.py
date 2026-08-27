"""Prepare ABC plus a generated image/mask set for segmentation training."""

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def files_by_stem(directory):
    files = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    result = {path.stem: path for path in files}
    if len(result) != len(files):
        raise ValueError("Duplicate stems in %s" % directory)
    return result


def link_or_copy(source, destination, mode, counts):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        os.link(source, destination)
        counts["hardlink"] += 1
    else:
        shutil.copy2(source, destination)
        counts["copy"] += 1


def validate_pairs(source_root, expected_count):
    image_dir = source_root / "pcb" / "ACT-C" / "image"
    mask_dir = source_root / "pcb" / "ACT-C" / "mask"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            "Expected pcb/ACT-C/image and pcb/ACT-C/mask below %s" % source_root
        )
    images = files_by_stem(image_dir)
    masks = files_by_stem(mask_dir)
    missing_masks = sorted(set(images) - set(masks))
    missing_images = sorted(set(masks) - set(images))
    if missing_masks or missing_images:
        raise ValueError(
            "Unpaired files: missing_masks=%s missing_images=%s"
            % (missing_masks[:10], missing_images[:10])
        )
    if len(images) != expected_count:
        raise ValueError("Expected %d pairs, found %d" % (expected_count, len(images)))
    empty_masks = []
    for stem, mask_path in masks.items():
        with Image.open(mask_path) as mask:
            if mask.convert("L").getbbox() is None:
                empty_masks.append(stem)
    if empty_masks:
        raise ValueError("Empty masks found: %s" % empty_masks[:20])
    return images, masks


def clone_base_split(base_split, staging, mode, counts):
    required = [
        base_split / "generated" / "pcb" / category
        for category in ("A", "B", "C")
    ] + [base_split / "mvtec" / "pcb"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing base split paths:\n" + "\n".join(missing))
    for source in sorted(path for path in base_split.rglob("*") if path.is_file()):
        if source.name == "split_summary.json":
            continue
        link_or_copy(source, staging / source.relative_to(base_split), mode, counts)


def prepare(source_root, base_split, output, category, seed, val_ratio,
            expected_count, file_mode):
    if output.exists():
        raise FileExistsError("Refusing to overwrite existing output: %s" % output)
    staging = output.parent / (".%s.tmp-%d" % (output.name, os.getpid()))
    if staging.exists():
        raise FileExistsError("Temporary output already exists: %s" % staging)

    images, masks = validate_pairs(source_root, expected_count)
    stems = sorted(images)
    shuffled = list(stems)
    random.Random(seed).shuffle(shuffled)
    val_count = int(round(len(stems) * val_ratio))
    if val_count <= 0 or val_count >= len(stems):
        raise ValueError("val_ratio produces an empty train or validation split")
    val_stems = set(shuffled[:val_count])
    counts = Counter()
    manifest = []

    try:
        staging.mkdir(parents=True)
        clone_base_split(base_split, staging, file_mode, counts)
        for stem in stems:
            split = "val" if stem in val_stems else "train"
            if split == "train":
                dst_image = staging / "generated" / "pcb" / category / "image" / images[stem].name
                dst_mask = staging / "generated" / "pcb" / category / "mask" / masks[stem].name
                link_or_copy(images[stem], dst_image, file_mode, counts)
                link_or_copy(masks[stem], dst_mask, file_mode, counts)
            else:
                output_stem = category + "__" + stem
                dst_image = staging / "mvtec" / "pcb" / "test" / "ACT-C" / (
                    output_stem + images[stem].suffix.lower()
                )
                dst_mask = staging / "mvtec" / "pcb" / "ground_truth" / "ACT-C" / (
                    output_stem + "_mask.png"
                )
                link_or_copy(images[stem], dst_image, file_mode, counts)
                dst_mask.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(masks[stem]) as mask:
                    binary = mask.convert("L").point(lambda value: 255 if value > 127 else 0)
                    binary.save(dst_mask, format="PNG", optimize=False)
                counts["converted_val_mask"] += 1
            manifest.append({
                "stem": stem,
                "split": split,
                "source_image": str(images[stem]),
                "source_mask": str(masks[stem]),
                "output_image": str(dst_image.relative_to(staging)),
                "output_mask": str(dst_mask.relative_to(staging)),
            })

        with (staging / "generated_manifest.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)

        base_summary = json.loads(
            (base_split / "split_summary.json").read_text(encoding="utf-8")
        )
        categories = dict(base_summary["categories"])
        categories[category] = {
            "total": len(stems),
            "train": len(stems) - val_count,
            "val": val_count,
        }
        summary = {
            "seed": seed,
            "val_ratio": val_ratio,
            "base_split": str(base_split),
            "source_generated": str(source_root),
            "normal": base_summary["normal"],
            "categories": categories,
            "file_operations": dict(sorted(counts.items())),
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
    parser.add_argument("--source_root", type=Path, required=True)
    parser.add_argument(
        "--base_split", type=Path,
        default=project_root / "data" / "segmentation" / "splits" / "exp1_ABC_seed42",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--category", default="D_defectloss005_gs1000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--expected_count", type=int, default=200)
    parser.add_argument("--file_mode", choices=("hardlink", "copy"), default="hardlink")
    args = parser.parse_args()
    prepare(
        args.source_root.resolve(), args.base_split.resolve(), args.output.resolve(),
        args.category, args.seed, args.val_ratio, args.expected_count, args.file_mode,
    )


if __name__ == "__main__":
    main()

"""Prepare matched ABCD+generated and D-only+generated segmentation splits.

The generated source may contain more samples than requested. Numeric stems are
sorted numerically and the first ``generated_count`` pairs are selected. Both
experiments reuse the exact same generated train/validation assignment.
"""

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
    files = [
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    result = {path.stem: path for path in files}
    if len(result) != len(files):
        raise ValueError("Duplicate stems in %s" % directory)
    return result


def selected_generated_pairs(source_root, generated_count):
    image_dir = source_root / "pcb" / "ACT-C" / "image"
    mask_dir = source_root / "pcb" / "ACT-C" / "mask"
    images = files_by_stem(image_dir)
    masks = files_by_stem(mask_dir)
    if set(images) != set(masks):
        raise ValueError("Generated image/mask stems do not match")
    nonnumeric = sorted(stem for stem in images if not stem.isdigit())
    if nonnumeric:
        raise ValueError("Expected numeric generated stems, found: %s" % nonnumeric[:10])
    stems = sorted(images, key=lambda stem: int(stem))
    if len(stems) < generated_count:
        raise ValueError(
            "Requested %d generated pairs, found %d" % (generated_count, len(stems))
        )
    selected = stems[:generated_count]
    expected = [str(index) for index in range(generated_count)]
    if selected != expected:
        raise ValueError(
            "The first generated pairs are not contiguous 0..%d" % (generated_count - 1)
        )
    empty = []
    for stem in selected:
        with Image.open(masks[stem]) as mask:
            if mask.convert("L").getbbox() is None:
                empty.append(stem)
    if empty:
        raise ValueError("Empty selected masks: %s" % empty[:20])
    return images, masks, selected


def link_or_copy(source, destination, mode, counts):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        os.link(source, destination)
        counts["hardlink"] += 1
    else:
        shutil.copy2(source, destination)
        counts["copy"] += 1


def include_d_only(relative_path):
    parts = relative_path.parts
    if parts[:3] == ("generated", "pcb", "D_real"):
        return True
    if parts[:4] in {
        ("mvtec", "pcb", "train", "good"),
        ("mvtec", "pcb", "test", "good"),
    }:
        return True
    if parts[:4] in {
        ("mvtec", "pcb", "test", "ACT-C"),
        ("mvtec", "pcb", "ground_truth", "ACT-C"),
    }:
        return len(parts) == 5 and parts[4].startswith("D_real__")
    return False


def clone_base(base_split, staging, mode, counts, d_only):
    for source in sorted(path for path in base_split.rglob("*") if path.is_file()):
        relative = source.relative_to(base_split)
        if source.name == "split_summary.json":
            continue
        if d_only and not include_d_only(relative):
            continue
        link_or_copy(source, staging / relative, mode, counts)


def prepare_one(source_root, base_split, output, images, masks, stems,
                val_stems, category, file_mode, d_only, seed, val_ratio):
    if output.exists():
        raise FileExistsError("Refusing to overwrite existing output: %s" % output)
    staging = output.parent / (".%s.tmp-%d" % (output.name, os.getpid()))
    if staging.exists():
        raise FileExistsError("Temporary output already exists: %s" % staging)
    counts = Counter()
    manifest = []
    try:
        staging.mkdir(parents=True)
        clone_base(base_split, staging, file_mode, counts, d_only)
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

        base_summary = json.loads(
            (base_split / "split_summary.json").read_text(encoding="utf-8")
        )
        categories = dict(base_summary["categories"])
        if d_only:
            categories = {"D_real": categories["D_real"]}
        categories[category] = {
            "total": len(stems),
            "train": len(stems) - len(val_stems),
            "val": len(val_stems),
        }
        summary = {
            "seed": seed,
            "val_ratio": val_ratio,
            "base_split": str(base_split),
            "source_generated": str(source_root),
            "selected_generated_stems": "%s..%s" % (stems[0], stems[-1]),
            "experiment": "D+generated" if d_only else "ABCD+generated",
            "normal": base_summary["normal"],
            "categories": categories,
            "file_operations": dict(sorted(counts.items())),
        }
        with (staging / "generated_manifest.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
        (staging / "split_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        staging.rename(output)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("Prepared experiment:", output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", type=Path, required=True)
    parser.add_argument(
        "--base_split", type=Path,
        default=project_root / "data" / "segmentation" / "splits" / "exp3_ABC_Dreal_seed42",
    )
    parser.add_argument("--output_abcd", type=Path, required=True)
    parser.add_argument("--output_d", type=Path, required=True)
    parser.add_argument("--category", default="D_generated_gs500")
    parser.add_argument("--generated_count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--file_mode", choices=("hardlink", "copy"), default="hardlink")
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    base_split = args.base_split.resolve()
    output_abcd = args.output_abcd.resolve()
    output_d = args.output_d.resolve()
    images, masks, stems = selected_generated_pairs(source_root, args.generated_count)
    shuffled = list(stems)
    random.Random(args.seed).shuffle(shuffled)
    val_count = int(round(len(stems) * args.val_ratio))
    if val_count <= 0 or val_count >= len(stems):
        raise ValueError("val_ratio produces an empty train or validation split")
    val_stems = set(shuffled[:val_count])

    prepare_one(
        source_root, base_split, output_abcd, images, masks, stems, val_stems,
        args.category, args.file_mode, False, args.seed, args.val_ratio,
    )
    prepare_one(
        source_root, base_split, output_d, images, masks, stems, val_stems,
        args.category, args.file_mode, True, args.seed, args.val_ratio,
    )


if __name__ == "__main__":
    main()

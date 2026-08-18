import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def load_pair(images_dir: Path, annotations_dir: Path):
    images = {path.stem: path for path in images_dir.iterdir() if path.is_file()}
    annotations = {path.stem: path for path in annotations_dir.glob("*.json")}
    if images.keys() != annotations.keys():
        missing_json = sorted(images.keys() - annotations.keys())
        missing_image = sorted(annotations.keys() - images.keys())
        raise RuntimeError(
            f"Image/JSON mismatch: missing_json={missing_json}, "
            f"missing_image={missing_image}"
        )
    return images, annotations


def read_annotation(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_png(source: Path, destination: Path):
    with Image.open(source) as image:
        image.convert("RGB").save(destination, format="PNG")


def polygon_mask(annotation, image_size, expected_label):
    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)
    shapes = annotation.get("shapes", [])
    if not shapes:
        raise ValueError("Cannot make an anomaly mask from an empty annotation")
    for shape in shapes:
        label = shape.get("label")
        shape_type = shape.get("shape_type", "polygon")
        points = shape.get("points", [])
        if label != expected_label:
            raise ValueError(f"Unexpected label {label!r}; expected {expected_label!r}")
        if shape_type != "polygon" or len(points) < 3:
            raise ValueError(f"Unsupported annotation: type={shape_type}, points={len(points)}")
        draw.polygon([(float(x), float(y)) for x, y in points], fill=255)
    return mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", type=Path, default=Path("data"))
    parser.add_argument("--output_root", type=Path, default=Path("data/mvtec"))
    parser.add_argument("--category", default="pcb")
    parser.add_argument("--anomaly", default="GE2-C")
    args = parser.parse_args()

    output = args.output_root / args.category
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}. Remove it explicitly before rebuilding."
        )

    normal_dir = output / "train" / "good"
    anomaly_dir = output / "test" / args.anomaly
    mask_dir = output / "ground_truth" / args.anomaly
    for directory in (normal_dir, anomaly_dir, mask_dir):
        directory.mkdir(parents=True, exist_ok=False)

    true_images, true_annotations = load_pair(
        args.source_root / "true" / "Images",
        args.source_root / "true" / "Annotations",
    )
    detect_images, detect_annotations = load_pair(
        args.source_root / "detect" / "Images",
        args.source_root / "detect" / "Annotations",
    )

    normal_sources = []
    anomaly_sources = []

    for stem in sorted(true_images):
        annotation = read_annotation(true_annotations[stem])
        if annotation.get("shapes", []):
            raise ValueError(f"Expected an empty normal annotation: {true_annotations[stem]}")
        normal_sources.append(("true", stem, true_images[stem]))

    for stem in sorted(detect_images):
        annotation = read_annotation(detect_annotations[stem])
        if annotation.get("shapes", []):
            anomaly_sources.append((stem, detect_images[stem], annotation))
        else:
            normal_sources.append(("detect-empty", stem, detect_images[stem]))

    manifest = {
        "category": args.category,
        "anomaly": args.anomaly,
        "normal": [],
        "defect": [],
    }

    for index, (source_group, stem, source_path) in enumerate(normal_sources):
        filename = f"{index:03d}.png"
        save_png(source_path, normal_dir / filename)
        manifest["normal"].append({
            "output": f"train/good/{filename}",
            "source_group": source_group,
            "source_image": str(source_path.as_posix()),
            "source_stem": stem,
        })

    for index, (stem, source_path, annotation) in enumerate(anomaly_sources):
        image_filename = f"{index:03d}.png"
        mask_filename = f"{index:03d}_mask.png"
        with Image.open(source_path) as image:
            rgb = image.convert("RGB")
            rgb.save(anomaly_dir / image_filename, format="PNG")
            mask = polygon_mask(annotation, rgb.size, args.anomaly)
            if mask.getbbox() is None:
                raise ValueError(f"Generated an empty mask for {stem}")
            mask.save(mask_dir / mask_filename, format="PNG")
        manifest["defect"].append({
            "output_image": f"test/{args.anomaly}/{image_filename}",
            "output_mask": f"ground_truth/{args.anomaly}/{mask_filename}",
            "source_image": str(source_path.as_posix()),
            "source_annotation": str(detect_annotations[stem].as_posix()),
            "source_stem": stem,
        })

    with (output / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print(f"Created: {output}")
    print(f"Normal images: {len(normal_sources)}")
    print(f"Defect images/masks: {len(anomaly_sources)}")


if __name__ == "__main__":
    main()

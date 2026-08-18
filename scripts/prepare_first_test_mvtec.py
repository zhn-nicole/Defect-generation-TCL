#!/usr/bin/env python3
"""Convert data_first_test into the MVTec-style layout used by this project."""

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw


IMAGE_SUFFIXES = {'.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff'}


def image_files(directory):
    return {
        path.stem: path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def polygon_mask(annotation, image_size, accepted_labels):
    mask = Image.new('L', image_size, 0)
    draw = ImageDraw.Draw(mask)
    shape_count = 0
    for shape in annotation.get('shapes', []):
        label = shape.get('label')
        shape_type = shape.get('shape_type', 'polygon')
        points = shape.get('points', [])
        if label not in accepted_labels:
            raise ValueError(f'Unsupported label {label!r}; accepted={sorted(accepted_labels)}')
        if shape_type != 'polygon' or len(points) < 3:
            raise ValueError(
                f'Unsupported shape for label {label!r}: type={shape_type}, points={len(points)}'
            )
        draw.polygon([(float(x), float(y)) for x, y in points], fill=255)
        shape_count += 1
    if shape_count == 0 or mask.getbbox() is None:
        raise ValueError('Annotation has no non-empty accepted polygon')
    return mask, shape_count


def copy_with_sequential_name(source, destination_without_suffix):
    destination = destination_without_suffix.with_suffix(source.suffix.lower())
    shutil.copy2(source, destination)
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source_root', type=Path, default=Path('data_first_test'))
    parser.add_argument('--output_root', type=Path, default=Path('data_first_test_mvtec'))
    parser.add_argument(
        '--defect_root',
        type=Path,
        default=None,
        help='optional directory containing Images/ and Annotations/',
    )
    parser.add_argument(
        '--normal_root',
        type=Path,
        default=None,
        help='optional directory containing normal images',
    )
    parser.add_argument('--category', default='pcb')
    parser.add_argument('--anomaly', default='GE2-C')
    parser.add_argument('--labels', nargs='+', default=['OK', 'ACT-C'])
    args = parser.parse_args()

    defect_root = args.defect_root or (args.source_root / 'T4-ABCD-generation')
    defect_images_dir = defect_root / 'Images'
    annotations_dir = defect_root / 'Annotations'
    normal_images_dir = args.normal_root or (args.source_root / 'D-normal' / 'Q16 ACT NF')
    output = args.output_root / args.category
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')

    normal_dir = output / 'train' / 'good'
    defect_dir = output / 'test' / args.anomaly
    mask_dir = output / 'ground_truth' / args.anomaly
    for directory in (normal_dir, defect_dir, mask_dir):
        directory.mkdir(parents=True, exist_ok=False)

    defect_images = image_files(defect_images_dir)
    annotations = {path.stem: path for path in annotations_dir.glob('*.json')}
    normal_images = sorted(
        (path for path in normal_images_dir.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.name,
    )
    missing_json = sorted(defect_images.keys() - annotations.keys())
    missing_image = sorted(annotations.keys() - defect_images.keys())
    if missing_json or missing_image:
        raise ValueError(
            f'Image/JSON pairing mismatch: missing_json={missing_json[:10]}, '
            f'missing_image={missing_image[:10]}'
        )

    manifest = {
        'category': args.category,
        'anomaly': args.anomaly,
        'source_labels': sorted(set(args.labels)),
        'normal': [],
        'defect': [],
    }

    for index, source in enumerate(normal_images):
        stem = f'{index:06d}'
        destination = copy_with_sequential_name(source, normal_dir / stem)
        manifest['normal'].append({
            'output': destination.relative_to(output).as_posix(),
            'source_image': source.as_posix(),
            'source_stem': source.stem,
        })

    accepted_labels = set(args.labels)
    for index, stem in enumerate(sorted(defect_images)):
        source_image = defect_images[stem]
        source_annotation = annotations[stem]
        with source_annotation.open('r', encoding='utf-8') as handle:
            annotation = json.load(handle)
        with Image.open(source_image) as image:
            actual_size = image.size
        declared_size = (annotation.get('imageWidth'), annotation.get('imageHeight'))
        if declared_size != actual_size:
            raise ValueError(
                f'Image/JSON size mismatch for {stem}: json={declared_size}, image={actual_size}'
            )
        mask, shape_count = polygon_mask(annotation, actual_size, accepted_labels)
        output_stem = f'{index:06d}'
        output_image = copy_with_sequential_name(source_image, defect_dir / output_stem)
        output_mask = mask_dir / f'{output_stem}_mask.png'
        mask.save(output_mask, format='PNG')
        manifest['defect'].append({
            'output_image': output_image.relative_to(output).as_posix(),
            'output_mask': output_mask.relative_to(output).as_posix(),
            'source_image': source_image.as_posix(),
            'source_annotation': source_annotation.as_posix(),
            'source_stem': stem,
            'source_labels': sorted({shape.get('label') for shape in annotation.get('shapes', [])}),
            'shape_count': shape_count,
        })

    with (output / 'manifest.json').open('w', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print(f'Created: {output}')
    print(f'Normal images: {len(manifest["normal"])}')
    print(f'Defect image/mask pairs: {len(manifest["defect"])}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Build a 1,500-sample seed-43 set with semantic mask-pair uniqueness."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    (
        "existing_seed43",
        ROOT / "generated_d_rgb_controlnet_1800_1500/round_02_seed43/pcb/GE2-C",
    ),
    (
        "diverse_batch_02_seed43",
        ROOT
        / "generated_d_rgb_controlnet_1800_diverse1500_seed43"
        / "batch_02_seed43/pcb/GE2-C",
    ),
    (
        "diverse_batch_03_seed43",
        ROOT
        / "generated_d_rgb_controlnet_1800_diverse1500_seed43"
        / "batch_03_seed43/pcb/GE2-C",
    ),
]
DESTINATION = (
    ROOT
    / "generated_d_rgb_controlnet_1800_diverse1500_seed43"
    / "final_1500/pcb/GE2-C"
)
IMAGE_DIRS = ("image", "image-mask", "mask", "ori", "raw-image", "recon")
TARGET_COUNT = 1500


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


def main() -> None:
    if DESTINATION.exists() and any(DESTINATION.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty destination: {DESTINATION}")

    candidates = []
    for batch_name, batch_root in SOURCES:
        metadata_dir = batch_root / "metadata"
        metadata_paths = sorted(
            metadata_dir.glob("*.json"), key=lambda path: int(path.stem)
        )
        for metadata_path in metadata_paths:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            mask_source = ROOT / metadata["mask_source"]
            mask_digest = sha256(mask_source)
            candidates.append(
                {
                    "batch_name": batch_name,
                    "batch_root": batch_root,
                    "source_index": int(metadata_path.stem),
                    "metadata": metadata,
                    "mask_sha256": mask_digest,
                    "semantic_key": (metadata["normal_source"], mask_digest),
                }
            )

    selected = []
    semantic_keys = set()
    for candidate in candidates:
        if candidate["semantic_key"] in semantic_keys:
            continue
        semantic_keys.add(candidate["semantic_key"])
        selected.append(candidate)
        if len(selected) == TARGET_COUNT:
            break

    if len(selected) != TARGET_COUNT:
        raise RuntimeError(
            f"Only found {len(selected)} semantically unique samples; "
            f"{TARGET_COUNT} required."
        )

    for directory in (*IMAGE_DIRS, "metadata"):
        (DESTINATION / directory).mkdir(parents=True, exist_ok=True)

    manifest = []
    for output_index, candidate in enumerate(selected):
        source_index = candidate["source_index"]
        for directory in IMAGE_DIRS:
            source = candidate["batch_root"] / directory / f"{source_index}.png"
            if not source.is_file():
                raise FileNotFoundError(source)
            link_or_copy(source, DESTINATION / directory / f"{output_index}.png")

        metadata = dict(candidate["metadata"])
        metadata["output_index"] = output_index
        metadata["selection_source_batch"] = candidate["batch_name"]
        metadata["selection_source_index"] = source_index
        metadata["mask_content_sha256"] = candidate["mask_sha256"]
        (DESTINATION / "metadata" / f"{output_index}.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
            encoding="utf-8",
        )
        manifest.append(
            {
                "output_index": output_index,
                "source_batch": candidate["batch_name"],
                "source_index": source_index,
                "normal_source": metadata["normal_source"],
                "mask_source": metadata["mask_source"],
                "mask_content_sha256": candidate["mask_sha256"],
            }
        )

    manifest_path = DESTINATION.parent.parent / "selection_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "count": TARGET_COUNT,
                "uniqueness_key": ["normal_source", "mask_content_sha256"],
                "samples": manifest,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    counts = {}
    for item in manifest:
        counts[item["source_batch"]] = counts.get(item["source_batch"], 0) + 1
    print(f"Built {TARGET_COUNT} samples at {DESTINATION}")
    print(f"Source counts: {counts}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

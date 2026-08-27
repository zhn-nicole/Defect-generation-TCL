import os
import numpy as np
import PIL
import torch
from PIL import Image
RESAMPLING = getattr(Image, "Resampling", Image)
from torch.utils.data import Dataset
from torchvision import transforms
import json
import random
from .mask_generate import generate_mask
import cv2
from utils import random_transform
import numpy as np


def _numbered_filename_key(filename):
    """Sort converted MVTec files by their complete numeric prefix."""
    stem = os.path.splitext(filename)[0]
    numeric_prefix = stem.split("_", 1)[0]
    try:
        return (0, int(numeric_prefix), filename)
    except ValueError:
        return (1, numeric_prefix, filename)


def crop_native_patch_around_mask(img, mask, patch_size=256):
    """Crop an image/mask pair at native resolution, centered on the mask."""
    img = np.asarray(img, dtype=np.uint8)
    mask = np.asarray(mask, dtype=np.float32)
    if mask.shape[:2] != img.shape[:2]:
        mask = np.asarray(
            Image.fromarray(mask).resize((img.shape[1], img.shape[0]), resample=RESAMPLING.NEAREST),
            dtype=np.float32,
        )
    patch_size = int(patch_size)
    if img.shape[0] < patch_size or img.shape[1] < patch_size:
        raise ValueError(f"Image size {img.shape[1]}x{img.shape[0]} is smaller than patch {patch_size}")
    ys, xs = np.where(mask >= 127.5)
    if len(xs):
        center_x = int(round((int(xs.min()) + int(xs.max())) / 2))
        center_y = int(round((int(ys.min()) + int(ys.max())) / 2))
    else:
        center_x, center_y = img.shape[1] // 2, img.shape[0] // 2
    left = min(max(center_x - patch_size // 2, 0), img.shape[1] - patch_size)
    top = min(max(center_y - patch_size // 2, 0), img.shape[0] - patch_size)
    right, bottom = left + patch_size, top + patch_size
    return img[top:bottom, left:right], mask[top:bottom, left:right], (left, top, right, bottom)


def _normalized_gray(image, size=96):
    gray = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


def _masked_structure_scores(reference, mask, candidates):
    """Color-invariant image/edge distance measured only outside the defect mask."""
    valid = mask < 0.5
    if valid.sum() < 64:
        valid = np.ones_like(valid, dtype=bool)

    def normalize(values):
        mean = values[:, valid].mean(axis=1, keepdims=True)
        std = values[:, valid].std(axis=1, keepdims=True) + 1e-6
        return (values - mean[:, None]) / std[:, None]

    ref = normalize(reference[None])[0]
    normal = normalize(candidates)
    intensity = np.mean(np.abs(normal[:, valid] - ref[valid]), axis=1)
    ref_edge = cv2.Sobel(ref, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(ref, cv2.CV_32F, 0, 1) ** 2
    normal_edge = np.stack([
        cv2.Sobel(item, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(item, cv2.CV_32F, 0, 1) ** 2
        for item in normal
    ])
    edge = np.mean(np.abs(normal_edge[:, valid] - ref_edge[valid]), axis=1)
    edge = edge / (np.median(edge) + 1e-6)
    return 0.8 * intensity + 0.2 * edge


def _mask_guided_hungarian_costs(mask_files, reference_files, normal_files, score_size=24):
    """Build a compact mask-guided context cost matrix.

    The defect pixels are excluded by the mask.  The remaining reference
    context is compared with every normal image using normalized intensity and
    edge descriptors.  Matrix algebra keeps this practical for thousands of
    masks and roughly five hundred normal images.
    """
    score_size = max(8, int(score_size))

    def descriptor(path):
        gray = _normalized_gray(np.asarray(Image.open(path).convert('RGB')), score_size)
        gray = (gray - gray.mean()) / (gray.std() + 1e-6)
        edge = cv2.Sobel(gray, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1) ** 2
        edge = (edge - edge.mean()) / (edge.std() + 1e-6)
        return gray.reshape(-1), edge.reshape(-1)

    normal_desc = [descriptor(path) for path in normal_files]
    normal_gray = np.stack([item[0] for item in normal_desc]).astype(np.float32)
    normal_edge = np.stack([item[1] for item in normal_desc]).astype(np.float32)

    reference_gray = []
    reference_edge = []
    valid_weights = []
    missing_references = 0
    for mask_path, reference_path in zip(mask_files, reference_files):
        mask = np.asarray(Image.open(mask_path).convert('L'))
        valid = cv2.resize(mask, (score_size, score_size), interpolation=cv2.INTER_NEAREST) < 127.5
        if valid.sum() < 32:
            valid = np.ones_like(valid, dtype=bool)
        valid_weights.append(valid.reshape(-1).astype(np.float32))
        if reference_path:
            gray, edge = descriptor(reference_path)
        else:
            # A generated mask may not have a same-stem reference defect.  A
            # neutral descriptor still permits balanced Hungarian assignment;
            # its score is a placement-balancing score rather than retrieval
            # similarity.
            missing_references += 1
            gray = np.zeros(score_size * score_size, dtype=np.float32)
            edge = np.zeros_like(gray)
        reference_gray.append(gray)
        reference_edge.append(edge)

    weights = np.stack(valid_weights).astype(np.float32)
    ref_gray = np.stack(reference_gray).astype(np.float32)
    ref_edge = np.stack(reference_edge).astype(np.float32)
    denominator = np.maximum(weights.sum(axis=1, keepdims=True), 1.0)

    def weighted_mse(reference, candidates):
        reference_term = (weights * reference ** 2).sum(axis=1, keepdims=True)
        candidate_term = weights @ (candidates ** 2).T
        cross_term = (weights * reference) @ candidates.T
        return np.maximum(reference_term + candidate_term - 2.0 * cross_term, 0.0) / denominator

    intensity_cost = weighted_mse(ref_gray, normal_gray)
    edge_cost = weighted_mse(ref_edge, normal_edge)
    intensity_scale = np.median(intensity_cost) + 1e-6
    edge_scale = np.median(edge_cost) + 1e-6
    costs = 0.8 * intensity_cost / intensity_scale + 0.2 * edge_cost / edge_scale
    return costs.astype(np.float32), missing_references


def _build_hungarian_assignments(mask_files, reference_files, normal_files, total_samples,
                                 score_size=24, reuse_penalty=2.0, seed=23,
                                 shuffle_masks=True):
    """Assign masks to normal images globally, reusing normals across rounds."""
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:
        raise RuntimeError(
            "Hungarian mask matching requires scipy (scipy.optimize.linear_sum_assignment)."
        ) from exc

    if not mask_files:
        raise ValueError("Hungarian matching requires at least one defect mask.")
    if not normal_files:
        raise ValueError("Hungarian matching requires at least one normal image.")

    costs, missing_references = _mask_guided_hungarian_costs(
        mask_files, reference_files, normal_files, score_size=score_size
    )
    if missing_references:
        print(
            f"Hungarian matching: {missing_references}/{len(mask_files)} masks have no "
            "same-stem reference image; balanced fallback costs will be used for them."
        )

    order = list(range(len(mask_files)))
    if shuffle_masks:
        random.Random(int(seed)).shuffle(order)
    pair_use_count = np.zeros_like(costs, dtype=np.int16)
    assignments = []
    cursor = 0
    assignment_round = 0
    target_count = max(1, int(total_samples))
    per_round = min(len(mask_files), len(normal_files))
    while len(assignments) < target_count:
        take = min(per_round, target_count - len(assignments))
        mask_indices = [order[(cursor + offset) % len(order)] for offset in range(take)]
        round_cost = costs[mask_indices].copy()
        if reuse_penalty > 0:
            round_cost += pair_use_count[mask_indices] * float(reuse_penalty)
        row_indices, normal_indices = linear_sum_assignment(round_cost)
        for row_idx, normal_idx in zip(row_indices.tolist(), normal_indices.tolist()):
            mask_idx = mask_indices[row_idx]
            assignments.append((
                mask_idx,
                normal_idx,
                float(costs[mask_idx, normal_idx]),
                assignment_round,
            ))
            pair_use_count[mask_idx, normal_idx] += 1
        cursor = (cursor + take) % len(order)
        assignment_round += 1

    return assignments


def _mask_size_record(mask_path, small_threshold=0.005, large_threshold=0.029,
                      safe_bbox_max=192):
    """Measure a mask and assign a stable full-image size bucket."""
    mask = np.asarray(Image.open(mask_path).convert('L')) >= 128
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError(f"Defect mask is empty: {mask_path}")
    bbox_width = int(xs.max() - xs.min() + 1)
    bbox_height = int(ys.max() - ys.min() + 1)
    area_pixels = int(mask.sum())
    area_ratio = float(area_pixels / mask.size)
    if area_ratio <= float(small_threshold):
        size_bucket = 'small'
    elif area_ratio <= float(large_threshold):
        size_bucket = 'medium'
    else:
        size_bucket = 'large'
    return {
        'size_bucket': size_bucket,
        'mask_area_pixels': area_pixels,
        'mask_area_ratio': area_ratio,
        'mask_bbox_width': bbox_width,
        'mask_bbox_height': bbox_height,
        'generation_safe': max(bbox_width, bbox_height) <= int(safe_bbox_max),
    }


def _assign_mask_size_buckets(records, mask_files, mode='quantile'):
    """Assign deterministic small/medium/large labels to mask records.

    Quantile mode ranks the complete mask library by full-image area ratio and
    splits it into thirds. When the count is not divisible by three, the
    largest bucket receives the remainder (for D193: 64/64/65). File names are
    used as a stable tie-break for masks with identical areas.

    Threshold mode preserves the archived fixed area-ratio labels already
    assigned by ``_mask_size_record``.
    """
    if mode == 'thresholds':
        return records
    if mode != 'quantile':
        raise ValueError(
            f"size_bucket_mode must be 'quantile' or 'thresholds', got {mode!r}"
        )

    count = len(records)
    if count == 0:
        return records
    order = sorted(
        range(count),
        key=lambda idx: (
            records[idx]['mask_area_ratio'],
            records[idx]['mask_area_pixels'],
            os.path.basename(mask_files[idx]),
        ),
    )
    small_end = count // 3
    medium_end = 2 * (count // 3)
    for rank, record_idx in enumerate(order):
        if rank < small_end:
            bucket = 'small'
        elif rank < medium_end:
            bucket = 'medium'
        else:
            bucket = 'large'
        records[record_idx]['size_bucket'] = bucket
        records[record_idx]['size_rank'] = rank
    return records


def _ratio_quotas(total_samples, ratios):
    """Convert ratios into exact integer quotas using largest remainders."""
    names = ('small', 'medium', 'large')
    values = np.asarray([float(ratios[name]) for name in names], dtype=np.float64)
    if np.any(values < 0) or not np.isclose(values.sum(), 1.0, atol=1e-6):
        raise ValueError(
            "small/medium/large sampling ratios must be non-negative and sum to 1, "
            f"got {values.tolist()} (sum={values.sum():.6f})."
        )
    exact = values * int(total_samples)
    quotas = np.floor(exact).astype(np.int64)
    remaining = int(total_samples) - int(quotas.sum())
    order = np.argsort(-(exact - quotas), kind='stable')
    for idx in order[:remaining]:
        quotas[idx] += 1
    return {name: int(quotas[idx]) for idx, name in enumerate(names)}


def _build_size_stratified_hungarian_assignments(
        mask_files, reference_files, normal_files, total_samples,
        ratios, small_threshold=0.005, large_threshold=0.029,
        safe_bbox_max=192, score_size=24, reuse_penalty=2.0,
        size_bucket_mode='quantile', safe_masks_only=True,
        seed=23, shuffle_masks=True):
    """Run independent Hungarian assignment for small/medium/large masks."""
    if float(small_threshold) >= float(large_threshold):
        raise ValueError(
            "small_area_threshold must be lower than large_area_threshold."
        )
    records = [
        _mask_size_record(
            path,
            small_threshold=small_threshold,
            large_threshold=large_threshold,
            safe_bbox_max=safe_bbox_max,
        )
        for path in mask_files
    ]
    records = _assign_mask_size_buckets(
        records,
        mask_files,
        mode=size_bucket_mode,
    )
    bucket_indices = {
        name: [
            idx for idx, record in enumerate(records)
            if record['size_bucket'] == name
            and (not safe_masks_only or record['generation_safe'])
        ]
        for name in ('small', 'medium', 'large')
    }
    quotas = _ratio_quotas(total_samples, ratios)
    assignments = []
    for bucket_offset, bucket_name in enumerate(('small', 'medium', 'large')):
        quota = quotas[bucket_name]
        indices = bucket_indices[bucket_name]
        if quota == 0:
            continue
        if not indices:
            raise ValueError(
                f"Cannot generate {quota} {bucket_name} samples: that mask bucket is empty."
            )
        local_assignments = _build_hungarian_assignments(
            [mask_files[idx] for idx in indices],
            [reference_files[idx] for idx in indices],
            normal_files,
            total_samples=quota,
            score_size=score_size,
            reuse_penalty=reuse_penalty,
            seed=int(seed) + bucket_offset,
            shuffle_masks=shuffle_masks,
        )
        for local_mask_idx, normal_idx, score, assignment_round in local_assignments:
            mask_idx = indices[local_mask_idx]
            assignments.append((
                mask_idx,
                normal_idx,
                score,
                assignment_round,
                bucket_name,
            ))
    # Interleave buckets with weighted fair scheduling. A global random
    # shuffle preserves only the final quotas and can front-load every medium
    # or large sample, making an interrupted test look badly imbalanced. This
    # ordering keeps every prefix close to the requested distribution while
    # preserving the exact final quotas.
    assignments_by_bucket = {
        name: [item for item in assignments if item[4] == name]
        for name in ('small', 'medium', 'large')
    }
    emitted = {name: 0 for name in assignments_by_bucket}
    positions = {name: 0 for name in assignments_by_bucket}
    interleaved = []
    total_quota = max(1, sum(quotas.values()))
    bucket_order = ('small', 'medium', 'large')
    while len(interleaved) < len(assignments):
        prefix_size = len(interleaved) + 1
        available = [
            name for name in bucket_order
            if positions[name] < len(assignments_by_bucket[name])
        ]
        selected = max(
            available,
            key=lambda name: (
                prefix_size * quotas[name] / total_quota - emitted[name],
                quotas[name] / total_quota,
                -bucket_order.index(name),
            ),
        )
        interleaved.append(assignments_by_bucket[selected][positions[selected]])
        positions[selected] += 1
        emitted[selected] += 1
    assignments = interleaved
    print(
        f"Size-stratified Hungarian quotas ({size_bucket_mode} buckets): "
        + ", ".join(
            f"{name}={quotas[name]} (library={len(bucket_indices[name])})"
            for name in ('small', 'medium', 'large')
        )
    )
    return assignments, records, quotas


def estimate_local_translation(reference, target, mask, patch_size=256, max_shift=12):
    """Estimate a small translation from reference coordinates to target coordinates."""
    ref_patch, mask_patch, box = crop_native_patch_around_mask(reference, mask, patch_size)
    left, top, right, bottom = box
    target_patch = np.asarray(target, dtype=np.uint8)[top:bottom, left:right]
    half = patch_size // 2
    ref_gray = _normalized_gray(ref_patch, half)
    target_gray = _normalized_gray(target_patch, half)
    small_mask = cv2.resize(mask_patch, (half, half), interpolation=cv2.INTER_NEAREST) >= 127.5
    small_mask = cv2.dilate(small_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    radius = max(1, int(round(max_shift * half / patch_size)))
    best_score, best_shift = float('inf'), (0, 0)
    h, w = ref_gray.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x0, x1 = max(0, -dx), min(w, w - dx)
            y0, y1 = max(0, -dy), min(h, h - dy)
            valid = ~small_mask[y0:y1, x0:x1]
            if valid.sum() < 128:
                continue
            a = ref_gray[y0:y1, x0:x1][valid]
            b = target_gray[y0 + dy:y1 + dy, x0 + dx:x1 + dx][valid]
            a = (a - a.mean()) / (a.std() + 1e-6)
            b = (b - b.mean()) / (b.std() + 1e-6)
            # Repetitive PCB patterns can create equally good periodic matches.
            # Prefer the smallest plausible correction unless structure clearly improves.
            score = float(np.mean(np.abs(a - b))) + 0.01 * (abs(dx) + abs(dy))
            if score < best_score:
                best_score = score
                best_shift = (int(round(dx * patch_size / half)), int(round(dy * patch_size / half)))
    return best_shift, best_score


def _sliding_positions(length, window, stride):
    last = length - window
    positions = list(range(0, last + 1, max(1, int(stride))))
    if not positions or positions[-1] != last:
        positions.append(last)
    return positions


def find_best_native_patch_location(reference, target, mask, patch_size=256, stride=16, score_size=96, chunk_size=128):
    """Find the best target patch location for a defect mask by context search.

    The reference defect image and its mask define the desired local structure
    around the defect.  We crop a native patch around that reference mask, then
    slide a patch of the same size over the normal target image and compare only
    the pixels outside the mask.  The returned mask patch keeps the defect at the
    same relative position inside the best target patch.
    """
    ref_patch, mask_patch, _ = crop_native_patch_around_mask(reference, mask, patch_size)
    target = np.asarray(target, dtype=np.uint8)
    height, width = target.shape[:2]
    patch_size = int(patch_size)
    if width < patch_size or height < patch_size:
        raise ValueError(f"Target image size {width}x{height} is smaller than patch {patch_size}")

    ref_gray = _normalized_gray(ref_patch, score_size)
    small_mask = cv2.resize(mask_patch, (score_size, score_size), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255.0
    # Slightly expand the ignored area so the real defect appearance does not
    # dominate the context matching score.
    small_mask = cv2.dilate((small_mask >= 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)

    boxes = []
    patches = []
    best_score = float("inf")
    best_box = (0, 0, patch_size, patch_size)
    best_patch = target[:patch_size, :patch_size]

    def evaluate_chunk(chunk_patches, chunk_boxes):
        nonlocal best_score, best_box, best_patch
        gray = np.stack([_normalized_gray(item, score_size) for item in chunk_patches])
        scores = _masked_structure_scores(ref_gray, small_mask, gray)
        best_idx = int(np.argmin(scores))
        if float(scores[best_idx]) < best_score:
            best_score = float(scores[best_idx])
            best_box = chunk_boxes[best_idx]
            best_patch = chunk_patches[best_idx]

    for top in _sliding_positions(height, patch_size, stride):
        for left in _sliding_positions(width, patch_size, stride):
            box = (left, top, left + patch_size, top + patch_size)
            boxes.append(box)
            patches.append(target[top:top + patch_size, left:left + patch_size])
            if len(patches) >= chunk_size:
                evaluate_chunk(patches, boxes)
                boxes, patches = [], []
    if patches:
        evaluate_chunk(patches, boxes)

    return best_patch.copy(), mask_patch.copy(), best_box, best_score

imagenet_templates_smallest = [
    'a photo of a {}',
]

imagenet_templates_small = [
    'a photo of a {}',
    'a rendering of a {}',
    'a cropped photo of the {}',
    'the photo of a {}',
    'a photo of a clean {}',
    'a photo of a dirty {}',
    'a dark photo of the {}',
    'a photo of my {}',
    'a photo of the cool {}',
    'a close-up photo of a {}',
    'a bright photo of the {}',
    'a cropped photo of a {}',
    'a photo of the {}',
    'a good photo of the {}',
    'a photo of one {}',
    'a close-up photo of the {}',
    'a rendition of the {}',
    'a photo of the clean {}',
    'a rendition of a {}',
    'a photo of a nice {}',
    'a good photo of a {}',
    'a photo of the nice {}',
    'a photo of the small {}',
    'a photo of the weird {}',
    'a photo of the large {}',
    'a photo of a cool {}',
    'a photo of a small {}',
    'an illustration of a {}',
    'a rendering of a {}',
    'a cropped photo of the {}',
    'the photo of a {}',
    'an illustration of a clean {}',
    'an illustration of a dirty {}',
    'a dark photo of the {}',
    'an illustration of my {}',
    'an illustration of the cool {}',
    'a close-up photo of a {}',
    'a bright photo of the {}',
    'a cropped photo of a {}',
    'an illustration of the {}',
    'a good photo of the {}',
    'an illustration of one {}',
    'a close-up photo of the {}',
    'a rendition of the {}',
    'an illustration of the clean {}',
    'a rendition of a {}',
    'an illustration of a nice {}',
    'a good photo of a {}',
    'an illustration of the nice {}',
    'an illustration of the small {}',
    'an illustration of the weird {}',
    'an illustration of the large {}',
    'an illustration of a cool {}',
    'an illustration of a small {}',
    'a depiction of a {}',
    'a rendering of a {}',
    'a cropped photo of the {}',
    'the photo of a {}',
    'a depiction of a clean {}',
    'a depiction of a dirty {}',
    'a dark photo of the {}',
    'a depiction of my {}',
    'a depiction of the cool {}',
    'a close-up photo of a {}',
    'a bright photo of the {}',
    'a cropped photo of a {}',
    'a depiction of the {}',
    'a good photo of the {}',
    'a depiction of one {}',
    'a close-up photo of the {}',
    'a rendition of the {}',
    'a depiction of the clean {}',
    'a rendition of a {}',
    'a depiction of a nice {}',
    'a good photo of a {}',
    'a depiction of the nice {}',
    'a depiction of the small {}',
    'a depiction of the weird {}',
    'a depiction of the large {}',
    'a depiction of a cool {}',
    'a depiction of a small {}',
]

imagenet_dual_templates_small = [
    'a photo of a {} with {}',
    'a rendering of a {} with {}',
    'a cropped photo of the {} with {}',
    'the photo of a {} with {}',
    'a photo of a clean {} with {}',
    'a photo of a dirty {} with {}',
    'a dark photo of the {} with {}',
    'a photo of my {} with {}',
    'a photo of the cool {} with {}',
    'a close-up photo of a {} with {}',
    'a bright photo of the {} with {}',
    'a cropped photo of a {} with {}',
    'a photo of the {} with {}',
    'a good photo of the {} with {}',
    'a photo of one {} with {}',
    'a close-up photo of the {} with {}',
    'a rendition of the {} with {}',
    'a photo of the clean {} with {}',
    'a rendition of a {} with {}',
    'a photo of a nice {} with {}',
    'a good photo of a {} with {}',
    'a photo of the nice {} with {}',
    'a photo of the small {} with {}',
    'a photo of the weird {} with {}',
    'a photo of the large {} with {}',
    'a photo of a cool {} with {}',
    'a photo of a small {} with {}',
]

per_img_token_list = [
    'א', 'ב', 'ג', 'ד', 'ה', 'ו', 'ז', 'ח', 'ט', 'י', 'כ', 'ל', 'מ', 'נ', 'ס', 'ע', 'פ', 'צ', 'ק', 'ר', 'ש', 'ת',
]

class Personalized_mvtec_encoder(Dataset):
    def __init__(self,
                 mvtec_path,
                 size=None,
                 repeats=1,
                 interpolation="bicubic",
                 flip_p=0.5,
                 set="train",
                 placeholder_token="*",
                 per_image_tokens=False,
                 center_crop=False,
                 mixing_prob=0.25,
                 coarse_class_text=None,
                 data_enhance=False,
                 random_mask=False,
                 native_patch=False,
                 use_all_anomalies=False,
                 size_bucket_mode='quantile',
                 small_area_threshold=0.005,
                 large_area_threshold=0.029,
                 safe_bbox_max=192,
                 **kwargs
                 ):
        self.data_enhance=None
        if data_enhance:
            self.data_enhance=random_transform()
        self.data_root=mvtec_path
        sample_anomaly_pairs=[]
        with open(os.path.join('name-anomaly.txt'),'r') as f:
            data = [line.strip() for line in f.read().splitlines() if line.strip()]
            for i in data:
                sample_name,anomaly_name=i.split('+')
                sample_anomaly_pairs.append((sample_name,anomaly_name))
        self.data=[]
        if data_enhance and not native_patch:
            size=512
        self.size = size
        self.interpolation = {"linear": RESAMPLING.BILINEAR,
                              "bilinear": RESAMPLING.BILINEAR,
                              "bicubic": RESAMPLING.BICUBIC,
                              "lanczos": RESAMPLING.LANCZOS,
                              }[interpolation]
        self.flip = transforms.RandomHorizontalFlip(p=flip_p)
        cnt=0
        for sample_name,anomaly_name in sample_anomaly_pairs:
            print(sample_name,anomaly_name)
            img_path=os.path.join(self.data_root,sample_name,'test',anomaly_name)
            mask_path=os.path.join(self.data_root,sample_name,'ground_truth',anomaly_name)
            img_files=os.listdir(img_path)
            mask_files=os.listdir(mask_path)
            img_files.sort(key=_numbered_filename_key)
            mask_files.sort(key=_numbered_filename_key)
            img_files=[os.path.join(img_path,file_name) for file_name in img_files]
            mask_files=[os.path.join(mask_path,file_name) for file_name in mask_files]
            mask_size_records = [
                _mask_size_record(
                    path,
                    small_threshold=small_area_threshold,
                    large_threshold=large_area_threshold,
                    safe_bbox_max=safe_bbox_max,
                )
                for path in mask_files
            ]
            mask_size_records = _assign_mask_size_buckets(
                mask_size_records,
                mask_files,
                mode=size_bucket_mode,
            )
            bucket_counts = {
                name: sum(
                    record['size_bucket'] == name
                    for record in mask_size_records
                )
                for name in ('small', 'medium', 'large')
            }
            print(
                f"Training mask size buckets ({size_bucket_mode}): "
                + ", ".join(f"{name}={bucket_counts[name]}" for name in ('small', 'medium', 'large'))
            )
            for idx in range(len(img_files)):
                if set=='train' and not use_all_anomalies and idx>len(img_files)//3:
                    break
                if set!='train':
                    if idx<len(img_files)//3:
                        continue
                    elif idx>len(img_files)//3+1:
                        break
                mask_filename = mask_files[idx]
                img_filename = img_files[idx]
                image = Image.open(img_filename)
                mask = Image.open(mask_filename).convert("L")
                if not image.mode == "RGB":
                    image = image.convert("RGB")
                img = np.array(image).astype(np.uint8)
                mas = np.array(mask).astype(np.float32)
                if native_patch:
                    img, mas, _ = crop_native_patch_around_mask(img, mas, size)
                image = Image.fromarray(img)
                mask = Image.fromarray(mas)
                if not native_patch:
                    image = image.resize((size, size), resample=self.interpolation)
                    mask = mask.resize((size, size), resample=self.interpolation)
                image = np.array(image).astype(np.uint8)
                mask = np.array(mask).astype(np.float32)
                image= (image / 127.5 - 1.0).astype(np.float32)
                mask = mask / 255.0
                mask[mask < 0.5] = 0
                mask[mask >= 0.5] = 1
                self.data.append((
                    image,
                    mask,
                    sample_name+'+'+anomaly_name,
                    mask_size_records[idx],
                ))

        self.num_images = len(self.data)
        self._length = self.num_images

        self.placeholder_token = placeholder_token

        self.per_image_tokens = per_image_tokens
        self.center_crop = center_crop
        self.mixing_prob = mixing_prob

        self.coarse_class_text = coarse_class_text

        if per_image_tokens:
            assert self.num_images < len(per_img_token_list), f"Can't use per-image tokens when the training set contains more than {len(per_img_token_list)} tokens. To enable larger sets, add more tokens to 'per_img_token_list'."

        if set == "train":
            self._length = self.num_images * repeats
        else:
            self._length = 4
        self.random_mask=random_mask
        self.native_patch=native_patch
        self.use_all_anomalies=use_all_anomalies



    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        idx=idx%self.num_images
        example = {}


        placeholder_string = self.placeholder_token
        if self.coarse_class_text:
            placeholder_string = f"{self.coarse_class_text} {placeholder_string}"

        if self.per_image_tokens and np.random.uniform() < self.mixing_prob:
            text = random.choice(imagenet_dual_templates_small).format(placeholder_string, per_img_token_list[i % self.num_images])
        else:
            text = random.choice(imagenet_templates_small).format(placeholder_string)
        image=self.data[idx][0]
        if self.random_mask:
            mask=generate_mask(256)
        else:
            mask=self.data[idx][1]
        example["caption"] = text
        example["image"] = image
        size_record = self.data[idx][3]
        example["defect_size"] = size_record["size_bucket"]
        example["mask_area_pixels"] = np.int64(size_record["mask_area_pixels"])
        example["mask_area_ratio"] = np.float32(size_record["mask_area_ratio"])
        example["mask_bbox_width"] = np.int64(size_record["mask_bbox_width"])
        example["mask_bbox_height"] = np.int64(size_record["mask_bbox_height"])
        example["generation_safe"] = np.bool_(size_record["generation_safe"])
        example["mask"] = mask
        example["name"]=self.data[idx][2]
        return example

class Personalized_mvtec_mask(Dataset):
    #返回sample_name的所有anomaly_name的mask
    def __init__(self,
                 mvtec_path,
                 sample_name,
                 anomaly_name,
                 size=256,
                 repeats=1,
                 interpolation="bicubic",
                 flip_p=0.5,
                 set="train",
                 placeholder_token="*",
                 per_image_tokens=False,
                 center_crop=False,
                 mixing_prob=0.25,
                 coarse_class_text=None,
                 **kwargs
                 ):
        self.data_root = mvtec_path
        self.img_path=os.path.join(self.data_root,sample_name,'test',anomaly_name)
        self.mask_path=os.path.join(self.data_root,sample_name,'ground_truth',anomaly_name)
        img_files=os.listdir(self.img_path)
        mask_files=os.listdir(self.mask_path)
        img_files.sort(key=_numbered_filename_key)
        mask_files.sort(key=_numbered_filename_key)
        l=len(mask_files)//3
        self.img_files=[os.path.join(self.img_path,file_name) for file_name in img_files[:l]]
        self.mask_files=[os.path.join(self.mask_path,file_name) for file_name in mask_files[:l]]
        self.num_images = len(self.img_files)
        self._length = len(mask_files)

        self.placeholder_token = placeholder_token

        self.per_image_tokens = per_image_tokens
        self.center_crop = center_crop
        self.mixing_prob = mixing_prob

        self.coarse_class_text = coarse_class_text

        if per_image_tokens:
            assert self.num_images < len(per_img_token_list), f"Can't use per-image tokens when the training set contains more than {len(per_img_token_list)} tokens. To enable larger sets, add more tokens to 'per_img_token_list'."

        if set == "train":
            self._length = self.num_images * repeats
        else:
            self._length = 4

        self.size = size
        self.interpolation = {"linear": RESAMPLING.BILINEAR,
                              "bilinear": RESAMPLING.BILINEAR,
                              "bicubic": RESAMPLING.BICUBIC,
                              "lanczos": RESAMPLING.LANCZOS,
                              }[interpolation]
        self.flip = transforms.RandomHorizontalFlip(p=flip_p)
    def __len__(self):
        return self._length

    def __getitem__(self, i):
        example = {}
        placeholder_string = self.placeholder_token
        if self.coarse_class_text:
            placeholder_string = f"{self.coarse_class_text} {placeholder_string}"

        if self.per_image_tokens and np.random.uniform() < self.mixing_prob:
            text = random.choice(imagenet_dual_templates_small).format(placeholder_string, per_img_token_list[i % self.num_images])
        else:
            text = random.choice(imagenet_templates_small).format(placeholder_string)

        example["caption"] = text
        idx = i % self.num_images
        source_filename = self.mask_files[idx]
        image = Image.open(source_filename)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        img = np.array(image).astype(np.uint8)
        image = Image.fromarray(img)
        if self.size is not None:
            image = image.resize((self.size, self.size), resample=self.interpolation)
        image = np.array(image).astype(np.uint8)
        example["image"] = (image / 127.5 - 1.0).astype(np.float32)
        return example


class Positive_sample_with_generated_mask(Dataset):
    #return the normal samples for sample_name with a randomly chosen mask.
    def __init__(self,
                 mvtec_path,
                 sample_name,
                 anomaly_name,
                 size=256,
                 repeats=1,
                 interpolation="bicubic",
                 flip_p=0.5,
                 set="train",
                 placeholder_token="*",
                 per_image_tokens=False,
                 center_crop=False,
                 mixing_prob=0.25,
                 coarse_class_text=None,
                 random_mask=False,
                 native_patch=False,
                 structure_match_top_k=0,
                 local_registration=False,
                 match_selection="random",
                 normal_candidates_per_mask=1,
                 shuffle_defects=False,
                 seed=23,
                 placement_search=False,
                 placement_stride=16,
                 mask_root='./generated_mask',
                 hungarian_num_samples=0,
                 hungarian_score_size=24,
                 hungarian_reuse_penalty=2.0,
                 size_stratified_hungarian=False,
                 small_sample_ratio=0.85,
                 medium_sample_ratio=0.10,
                 large_sample_ratio=0.05,
                 small_area_threshold=0.005,
                 large_area_threshold=0.029,
                 size_bucket_mode='quantile',
                 safe_bbox_max=192,
                 safe_masks_only=True,
                 **kwargs
                 ):
        self.name=sample_name + '+' + anomaly_name
        self.data_root = mvtec_path
        self.mask_root=mask_root
        self.img_path=os.path.join(self.data_root,sample_name,'train','good')
        self.mask_path=os.path.join(self.mask_root,sample_name,anomaly_name)
        if not os.path.isdir(self.mask_path):
            fallback_mask_path = os.path.join(self.data_root, sample_name, 'ground_truth', anomaly_name)
            if os.path.isdir(fallback_mask_path):
                print(
                    f"generated mask path not found: {self.mask_path}; "
                    f"using ground-truth masks: {fallback_mask_path}"
                )
                self.mask_path = fallback_mask_path
        img_files=sorted(os.listdir(self.img_path))
        mask_files=sorted(os.listdir(self.mask_path))
        # img_files.sort(key=lambda x:int(x[:3]))
        # mask_files.sort(key=lambda x: int(x[:3]))
        self.img_files=[os.path.join(self.img_path,file_name) for file_name in img_files]
        self.mask_files=[os.path.join(self.mask_path,file_name) for file_name in mask_files]
        self.reference_path=os.path.join(self.data_root,sample_name,'test',anomaly_name)
        reference_by_stem = {}
        if os.path.isdir(self.reference_path):
            for filename in os.listdir(self.reference_path):
                reference_by_stem[os.path.splitext(filename)[0]] = os.path.join(self.reference_path, filename)
        self.reference_files=[]
        for filename in mask_files:
            stem=os.path.splitext(filename)[0]
            if stem.endswith('_mask'):
                stem=stem[:-5]
            self.reference_files.append(reference_by_stem.get(stem, ''))
        self.num_images = len(self.mask_files)
        self._length = self.num_images

        self.placeholder_token = placeholder_token

        self.per_image_tokens = per_image_tokens
        self.center_crop = center_crop
        self.mixing_prob = mixing_prob

        self.coarse_class_text = coarse_class_text

        if per_image_tokens:
            assert self.num_images < len(per_img_token_list), f"Can't use per-image tokens when the training set contains more than {len(per_img_token_list)} tokens. To enable larger sets, add more tokens to 'per_img_token_list'."

        self.size = size
        self.interpolation = {"linear": RESAMPLING.BILINEAR,
                              "bilinear": RESAMPLING.BILINEAR,
                              "bicubic": RESAMPLING.BICUBIC,
                              "lanczos": RESAMPLING.LANCZOS,
                              }[interpolation]
        self.flip = transforms.RandomHorizontalFlip(p=flip_p)
        self.random_mask=random_mask
        self.native_patch=native_patch
        self.structure_match_top_k=max(0, int(structure_match_top_k))
        self.local_registration=bool(local_registration)
        self.match_selection=match_selection
        self.normal_candidates_per_mask=max(1, int(normal_candidates_per_mask))
        self.shuffle_defects=bool(shuffle_defects)
        self.seed=int(seed)
        self.placement_search=bool(placement_search)
        self.placement_stride=max(1, int(placement_stride))
        self.safe_masks_only=bool(safe_masks_only)
        self.missing_reference_count=sum(1 for path in self.reference_files if not path)
        if self.placement_search and self.missing_reference_count:
            print(
                f"placement_search requested, but {self.missing_reference_count}/{len(self.reference_files)} "
                "masks have no paired reference defect image; those samples will fall back to fixed mask-centered crops."
            )
        self.defect_indices=list(range(self.num_images))
        if self.shuffle_defects:
            rng=random.Random(self.seed)
            rng.shuffle(self.defect_indices)
        self.hungarian_assignments=None
        self.mask_size_records=None
        self.size_quotas=None
        if int(hungarian_num_samples) > 0:
            if size_stratified_hungarian:
                (
                    self.hungarian_assignments,
                    self.mask_size_records,
                    self.size_quotas,
                ) = _build_size_stratified_hungarian_assignments(
                    self.mask_files,
                    self.reference_files,
                    self.img_files,
                    total_samples=int(hungarian_num_samples),
                    ratios={
                        'small': small_sample_ratio,
                        'medium': medium_sample_ratio,
                        'large': large_sample_ratio,
                    },
                    small_threshold=float(small_area_threshold),
                    large_threshold=float(large_area_threshold),
                    size_bucket_mode=str(size_bucket_mode),
                    safe_bbox_max=int(safe_bbox_max),
                    safe_masks_only=self.safe_masks_only,
                    score_size=int(hungarian_score_size),
                    reuse_penalty=float(hungarian_reuse_penalty),
                    seed=self.seed,
                    shuffle_masks=self.shuffle_defects,
                )
            else:
                base_assignments = _build_hungarian_assignments(
                    self.mask_files,
                    self.reference_files,
                    self.img_files,
                    total_samples=int(hungarian_num_samples),
                    score_size=int(hungarian_score_size),
                    reuse_penalty=float(hungarian_reuse_penalty),
                    seed=self.seed,
                    shuffle_masks=self.shuffle_defects,
                )
                self.hungarian_assignments = [
                    (*assignment, 'unassigned') for assignment in base_assignments
                ]
        self.retrieval_candidates=None
        if self.structure_match_top_k:
            normal_gray=np.stack([
                _normalized_gray(np.asarray(Image.open(path).convert('RGB')), 96)
                for path in self.img_files
            ])
            self.retrieval_candidates=[]
            for mask_path, reference_path in zip(self.mask_files, self.reference_files):
                if not reference_path:
                    self.retrieval_candidates.append([(path, float('nan')) for path in self.img_files])
                    continue
                reference=np.asarray(Image.open(reference_path).convert('RGB'))
                mask=np.asarray(Image.open(mask_path).convert('L'))
                ref_gray=_normalized_gray(reference, 96)
                small_mask=cv2.resize(mask, (96,96), interpolation=cv2.INTER_NEAREST).astype(np.float32)/255.0
                scores=_masked_structure_scores(ref_gray, small_mask, normal_gray)
                count=min(self.structure_match_top_k, len(self.img_files))
                indices=np.argsort(scores)[:count]
                self.retrieval_candidates.append([
                    (self.img_files[j], float(scores[j])) for j in indices
                ])
        if self.retrieval_candidates is not None and self.match_selection == "top":
            self.candidates_per_mask=min(self.normal_candidates_per_mask, self.structure_match_top_k, len(self.img_files))
        else:
            self.candidates_per_mask=1
        if set == "train":
            if self.hungarian_assignments is not None:
                self._length = len(self.hungarian_assignments)
            else:
                self._length = self.num_images * self.candidates_per_mask * repeats
        else:
            self._length = 4

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        example = {}


        placeholder_string = self.placeholder_token
        if self.coarse_class_text:
            placeholder_string = f"{self.coarse_class_text} {placeholder_string}"

        if self.per_image_tokens and np.random.uniform() < self.mixing_prob:
            text = random.choice(imagenet_dual_templates_small).format(placeholder_string, per_img_token_list[i % self.num_images])
        else:
            text = random.choice(imagenet_templates_small).format(placeholder_string)

        example["caption"] = text
        sample_idx = i % (self.num_images * self.candidates_per_mask)
        assignment_round = -1
        size_bucket = 'unassigned'
        if self.hungarian_assignments is not None:
            idx, normal_idx, match_score, assignment_round, size_bucket = self.hungarian_assignments[
                i % len(self.hungarian_assignments)
            ]
            target_filename = self.img_files[normal_idx]
            candidate_rank = -1
        elif self.match_selection == "top" and self.retrieval_candidates is not None:
            defect_pos = sample_idx // self.candidates_per_mask
            candidate_rank = sample_idx % self.candidates_per_mask
        else:
            defect_pos = sample_idx % self.num_images
            candidate_rank = -1
        if self.hungarian_assignments is None:
            idx = self.defect_indices[defect_pos]
        source_filename = self.mask_files[idx]
        if self.hungarian_assignments is not None:
            pass
        elif self.retrieval_candidates is not None:
            candidates = self.retrieval_candidates[idx]
            if self.match_selection == "top":
                target_filename, match_score = candidates[candidate_rank % len(candidates)]
            else:
                target_filename, match_score = random.choice(candidates)
        else:
            target_filename = self.img_files[random.randint(0,len(self.img_files)-1)]
            match_score = float('nan')
        image = Image.open(target_filename)
        mask = Image.open(source_filename).convert("L")
        if not image.mode == "RGB":
            image = image.convert("RGB")
        img = np.array(image).astype(np.uint8)
        mas = np.array(mask).astype(np.float32)
        registration_shift=(0,0)
        registration_score=float('nan')
        placement_score=float('nan')
        placement_box=None
        placement_search_used=False
        reference_filename=self.reference_files[idx]
        if self.placement_search and self.native_patch and reference_filename:
            reference=np.asarray(Image.open(reference_filename).convert('RGB'))
            img, mas, placement_box, placement_score = find_best_native_patch_location(
                reference,
                img,
                mas,
                patch_size=self.size,
                stride=self.placement_stride,
            )
            placement_search_used=True
        elif self.local_registration and reference_filename:
            reference=np.asarray(Image.open(reference_filename).convert('RGB'))
            registration_shift, registration_score=estimate_local_translation(reference,img,mas,self.size)
            matrix=np.float32([[1,0,registration_shift[0]],[0,1,registration_shift[1]]])
            mas=cv2.warpAffine(mas,matrix,(img.shape[1],img.shape[0]),flags=cv2.INTER_NEAREST,borderValue=0)
        if self.native_patch:
            if self.size is None:
                raise ValueError("native_patch requires a patch size")
            if placement_box is not None:
                left, top, right, bottom = placement_box
            else:
                img, mas, (left, top, right, bottom) = crop_native_patch_around_mask(img, mas, self.size)
            example["crop_box"] = np.asarray([left, top, right, bottom], dtype=np.int64)
            example["source_path"] = target_filename
            example["mask_path"] = source_filename
            example["reference_path"] = reference_filename
            example["match_score"] = np.float32(match_score)
            example["candidate_rank"] = np.int64(candidate_rank)
            example["assignment_round"] = np.int64(assignment_round)
            example["defect_size"] = size_bucket
            if self.mask_size_records is not None:
                size_record = self.mask_size_records[idx]
                example["mask_area_pixels"] = np.int64(size_record["mask_area_pixels"])
                example["mask_area_ratio"] = np.float32(size_record["mask_area_ratio"])
                example["mask_bbox_width"] = np.int64(size_record["mask_bbox_width"])
                example["mask_bbox_height"] = np.int64(size_record["mask_bbox_height"])
                example["generation_safe"] = np.bool_(size_record["generation_safe"])
            example["placement_score"] = np.float32(placement_score)
            example["placement_search"] = np.bool_(placement_search_used)
            example["placement_search_requested"] = np.bool_(self.placement_search)
            example["registration_shift"] = np.asarray(registration_shift, dtype=np.int64)
            example["registration_score"] = np.float32(registration_score)
            example["source_size"] = np.asarray([image.size[0], image.size[1]], dtype=np.int64)
            image = Image.fromarray(img)
            mask = Image.fromarray(mas)
        else:
            image = Image.fromarray(img)
            mask = Image.fromarray(mas)
        if self.size is not None and not self.native_patch:
            image = image.resize((self.size, self.size), resample=self.interpolation)
            mask = mask.resize((self.size, self.size), resample=self.interpolation)
            # mask = mask.resize((32, 32), resample=self.interpolation)
        # image = self.flip(image)
        # mask = self.flip(mask)
        image = np.array(image).astype(np.uint8)
        if self.random_mask:
            mask=generate_mask(self.size).numpy().astype(np.float32)*255
        else:
            mask = np.array(mask).astype(np.float32)
        example["image"] = (image / 127.5 - 1.0).astype(np.float32)
        mask = mask / 255.0
        mask[mask < 0.5] = 0
        mask[mask >= 0.5] = 1
        example["mask"] = mask
        example["name"]=self.name
        return example

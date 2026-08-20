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
from scipy.optimize import linear_sum_assignment
from utils import random_transform
import numpy as np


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


def mask_bbox_side(mask):
    """Return the longest non-zero mask bounding-box side in source pixels."""
    mask = np.asarray(mask)
    ys, xs = np.where(mask >= 127.5)
    if not len(xs):
        return 0
    return max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))


def adaptive_native_crop_size(mask, crop_sizes=(64, 128, 256), bbox_thresholds=(16, 48)):
    """Choose a physical crop size while keeping the network input size fixed.

    Thresholds are inclusive upper bounds for all crop sizes except the last.
    For example, sizes=(64,128,256), thresholds=(16,48) maps a 12 px defect to
    64, a 30 px defect to 128, and a 70 px defect to 256.
    """
    sizes = tuple(int(value) for value in crop_sizes)
    thresholds = tuple(int(value) for value in bbox_thresholds)
    if not sizes or any(value <= 0 for value in sizes):
        raise ValueError(f"adaptive crop sizes must be positive: {sizes}")
    if len(thresholds) != len(sizes) - 1:
        raise ValueError(
            "adaptive crop thresholds must contain exactly one fewer value "
            f"than crop sizes: sizes={sizes}, thresholds={thresholds}"
        )
    if tuple(sorted(sizes)) != sizes or tuple(sorted(thresholds)) != thresholds:
        raise ValueError(f"adaptive crop sizes/thresholds must be sorted: {sizes}, {thresholds}")
    side = mask_bbox_side(mask)
    for threshold, crop_size in zip(thresholds, sizes[:-1]):
        if side <= threshold:
            return crop_size
    return sizes[-1]


def numeric_sample_sort_key(path_or_name):
    """Sort sequential image/mask names by the complete numeric stem."""
    stem = os.path.splitext(os.path.basename(path_or_name))[0]
    if stem.endswith('_mask'):
        stem = stem[:-5]
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)


def deterministic_validation_indices(num_items, validation_samples):
    """Select a stable, evenly distributed validation subset."""
    count = min(max(int(validation_samples), 1), num_items)
    return np.unique(np.linspace(0, num_items - 1, num=count, dtype=np.int64))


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
                 adaptive_crop_sizes=None,
                 adaptive_crop_bbox_thresholds=None,
                 use_all_anomalies=False,
                 validation_samples=64,
                 max_mask_bbox_side=0,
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
        adaptive_crop_sizes = tuple(adaptive_crop_sizes or ())
        adaptive_crop_bbox_thresholds = tuple(adaptive_crop_bbox_thresholds or ())
        cnt=0
        for sample_name,anomaly_name in sample_anomaly_pairs:
            print(sample_name,anomaly_name)
            img_path=os.path.join(self.data_root,sample_name,'test',anomaly_name)
            mask_path=os.path.join(self.data_root,sample_name,'ground_truth',anomaly_name)
            img_files=os.listdir(img_path)
            mask_files=os.listdir(mask_path)
            img_files.sort(key=numeric_sample_sort_key)
            mask_files.sort(key=numeric_sample_sort_key)
            img_files=[os.path.join(img_path,file_name) for file_name in img_files]
            mask_files=[os.path.join(mask_path,file_name) for file_name in mask_files]
            max_mask_bbox_side=max(0, int(max_mask_bbox_side))
            if max_mask_bbox_side > 0:
                filtered_pairs=[]
                for img_filename, mask_filename in zip(img_files, mask_files):
                    mask_array=np.asarray(Image.open(mask_filename).convert('L')) >= 127.5
                    ys, xs=np.where(mask_array)
                    if len(xs) == 0:
                        continue
                    bbox_side=max(int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1))
                    if bbox_side <= max_mask_bbox_side:
                        filtered_pairs.append((img_filename, mask_filename))
                print(
                    f'Training small-defect filtering kept {len(filtered_pairs)}/{len(mask_files)} '
                    f'image/mask pairs with bbox side <= {max_mask_bbox_side}.'
                )
                img_files=[pair[0] for pair in filtered_pairs]
                mask_files=[pair[1] for pair in filtered_pairs]
                if not img_files:
                    raise ValueError('No training masks remain after max_mask_bbox_side filtering')
            indices = np.arange(len(img_files))
            validation_indices = deterministic_validation_indices(len(img_files), validation_samples)
            if set == 'train':
                if not use_all_anomalies:
                    indices = indices[:len(img_files) // 3 + 1]
                indices = np.setdiff1d(indices, validation_indices, assume_unique=True)
            else:
                indices = validation_indices
            for idx in indices:
                mask_filename = mask_files[idx]
                img_filename = img_files[idx]
                image = Image.open(img_filename)
                mask = Image.open(mask_filename).convert("L")
                if not image.mode == "RGB":
                    image = image.convert("RGB")
                img = np.array(image).astype(np.uint8)
                mas = np.array(mask).astype(np.float32)
                if native_patch:
                    crop_size = (
                        adaptive_native_crop_size(
                            mas, adaptive_crop_sizes, adaptive_crop_bbox_thresholds
                        )
                        if adaptive_crop_sizes else size
                    )
                    img, mas, _ = crop_native_patch_around_mask(img, mas, crop_size)
                    if crop_size != size:
                        img = np.asarray(
                            Image.fromarray(img).resize((size, size), resample=self.interpolation)
                        )
                        mas = np.asarray(
                            Image.fromarray(mas).resize((size, size), resample=RESAMPLING.NEAREST)
                        )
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
                self.data.append((image,mask,sample_name+'+'+anomaly_name))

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
            self._length = self.num_images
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
        img_files.sort(key=lambda x:int(x[:3]))
        mask_files.sort(key=lambda x: int(x[:3]))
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
                 native_crop_size=0,
                 adaptive_crop_sizes=None,
                 adaptive_crop_bbox_thresholds=None,
                 structure_match_top_k=0,
                 local_registration=False,
                 match_selection="random",
                 normal_candidates_per_mask=1,
                 shuffle_defects=False,
                 seed=23,
                 placement_search=False,
                 placement_stride=16,
                 global_one_to_one=False,
                 global_exclude_metadata_dirs=None,
                 max_mask_area_ratio=0.0,
                 max_mask_bbox_side=0,
                 mask_root='./generated_mask',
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
        self.max_mask_area_ratio=max(0.0, float(max_mask_area_ratio))
        self.max_mask_bbox_side=max(0, int(max_mask_bbox_side))
        kept_mask_files=[]
        kept_mask_stats=[]
        filtered_area=0
        filtered_bbox=0
        filtered_empty=0
        for filename in mask_files:
            mask_array=np.asarray(Image.open(os.path.join(self.mask_path, filename)).convert('L')) >= 127.5
            ys, xs=np.where(mask_array)
            if len(xs) == 0:
                filtered_empty += 1
                continue
            area_pixels=int(mask_array.sum())
            area_ratio=float(area_pixels / mask_array.size)
            bbox_width=int(xs.max() - xs.min() + 1)
            bbox_height=int(ys.max() - ys.min() + 1)
            bbox_side=max(bbox_width, bbox_height)
            if self.max_mask_area_ratio > 0 and area_ratio > self.max_mask_area_ratio:
                filtered_area += 1
                continue
            if self.max_mask_bbox_side > 0 and bbox_side > self.max_mask_bbox_side:
                filtered_bbox += 1
                continue
            kept_mask_files.append(filename)
            kept_mask_stats.append({
                'area_pixels': area_pixels,
                'area_ratio': area_ratio,
                'bbox_width': bbox_width,
                'bbox_height': bbox_height,
            })
        if not kept_mask_files:
            raise ValueError(
                'No masks remain after small-defect filtering: '
                f'max_mask_area_ratio={self.max_mask_area_ratio}, '
                f'max_mask_bbox_side={self.max_mask_bbox_side}'
            )
        if len(kept_mask_files) != len(mask_files):
            print(
                f'Small-defect mask filtering kept {len(kept_mask_files)}/{len(mask_files)} masks '
                f'(empty={filtered_empty}, area={filtered_area}, bbox={filtered_bbox}).'
            )
        mask_files=kept_mask_files
        # img_files.sort(key=lambda x:int(x[:3]))
        # mask_files.sort(key=lambda x: int(x[:3]))
        self.img_files=[os.path.join(self.img_path,file_name) for file_name in img_files]
        self.mask_files=[os.path.join(self.mask_path,file_name) for file_name in mask_files]
        self.mask_stats=kept_mask_stats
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
        self.native_crop_size=max(0, int(native_crop_size))
        self.adaptive_crop_sizes=tuple(int(value) for value in (adaptive_crop_sizes or ()))
        self.adaptive_crop_bbox_thresholds=tuple(
            int(value) for value in (adaptive_crop_bbox_thresholds or ())
        )
        if self.adaptive_crop_sizes:
            adaptive_native_crop_size(
                np.zeros((1, 1), dtype=np.uint8),
                self.adaptive_crop_sizes,
                self.adaptive_crop_bbox_thresholds,
            )
        self.structure_match_top_k=max(0, int(structure_match_top_k))
        self.local_registration=bool(local_registration)
        self.match_selection=match_selection
        self.normal_candidates_per_mask=max(1, int(normal_candidates_per_mask))
        self.shuffle_defects=bool(shuffle_defects)
        self.seed=int(seed)
        self.placement_search=bool(placement_search)
        self.placement_stride=max(1, int(placement_stride))
        self.global_one_to_one=bool(global_one_to_one)
        self.global_exclude_metadata_dirs=tuple(
            str(path) for path in (global_exclude_metadata_dirs or ())
        )
        # The existing constructor argument is named ``set``, so use a set
        # literal instead of calling the shadowed built-in set().
        self.global_excluded_pairs={*()}
        for metadata_dir in self.global_exclude_metadata_dirs:
            if not os.path.isdir(metadata_dir):
                raise ValueError(
                    f'Global pair-exclusion metadata directory does not exist: {metadata_dir}'
                )
            for metadata_name in sorted(os.listdir(metadata_dir)):
                if not metadata_name.endswith('.json'):
                    continue
                metadata_path=os.path.join(metadata_dir, metadata_name)
                with open(metadata_path, 'r') as metadata_file:
                    metadata=json.load(metadata_file)
                normal_source=metadata.get('normal_source')
                mask_source=metadata.get('mask_source')
                if normal_source and mask_source:
                    self.global_excluded_pairs.add((
                        os.path.normpath(mask_source),
                        os.path.normpath(normal_source),
                    ))
        if self.global_excluded_pairs and not self.global_one_to_one:
            raise ValueError(
                'global_exclude_metadata_dirs requires global_one_to_one'
            )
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
        self.retrieval_candidates=None
        self.global_assignments=None
        if self.structure_match_top_k:
            normal_gray=np.stack([
                _normalized_gray(np.asarray(Image.open(path).convert('RGB')), 96)
                for path in self.img_files
            ])
            self.retrieval_candidates=[]
            global_score_rows=[]
            for mask_path, reference_path in zip(self.mask_files, self.reference_files):
                if not reference_path:
                    self.retrieval_candidates.append([(path, float('nan')) for path in self.img_files])
                    global_score_rows.append(np.full(len(self.img_files), np.inf, dtype=np.float32))
                    continue
                reference=np.asarray(Image.open(reference_path).convert('RGB'))
                mask=np.asarray(Image.open(mask_path).convert('L'))
                ref_gray=_normalized_gray(reference, 96)
                small_mask=cv2.resize(mask, (96,96), interpolation=cv2.INTER_NEAREST).astype(np.float32)/255.0
                scores=_masked_structure_scores(ref_gray, small_mask, normal_gray)
                global_score_rows.append(scores.astype(np.float32, copy=False))
                count=min(self.structure_match_top_k, len(self.img_files))
                indices=np.argsort(scores)[:count]
                self.retrieval_candidates.append([
                    (self.img_files[j], float(scores[j])) for j in indices
                ])
            if self.global_one_to_one:
                score_matrix=np.stack(global_score_rows)
                valid_rows=np.isfinite(score_matrix).all(axis=1)
                if not valid_rows.any():
                    raise ValueError('Global one-to-one matching requires paired reference images for masks')
                valid_mask_indices=np.flatnonzero(valid_rows)
                valid_scores=score_matrix[valid_rows]
                if self.global_excluded_pairs:
                    mask_index_by_path={
                        os.path.normpath(path): index
                        for index, path in enumerate(self.mask_files)
                    }
                    normal_index_by_path={
                        os.path.normpath(path): index
                        for index, path in enumerate(self.img_files)
                    }
                    valid_row_by_mask_index={
                        int(mask_index): row
                        for row, mask_index in enumerate(valid_mask_indices)
                    }
                    finite_scores=valid_scores[np.isfinite(valid_scores)]
                    exclusion_penalty=(
                        float(finite_scores.max()) + 1.0e6
                        if finite_scores.size else 1.0e6
                    )
                    applied_exclusions=0
                    for mask_path, normal_path in self.global_excluded_pairs:
                        mask_index=mask_index_by_path.get(mask_path)
                        normal_index=normal_index_by_path.get(normal_path)
                        valid_row=valid_row_by_mask_index.get(mask_index)
                        if valid_row is None or normal_index is None:
                            continue
                        valid_scores[valid_row, normal_index]=exclusion_penalty
                        applied_exclusions += 1
                    print(
                        f'Global matching excluded {applied_exclusions} previously used '
                        f'mask-normal pairs loaded from '
                        f'{len(self.global_exclude_metadata_dirs)} metadata directories.'
                    )
                row_indices, normal_indices=linear_sum_assignment(valid_scores)
                self.global_assignments=[
                    (
                        int(valid_mask_indices[row]),
                        int(normal_idx),
                        float(valid_scores[row, normal_idx]),
                    )
                    for row, normal_idx in zip(row_indices, normal_indices)
                ]
                reused_assignments=[
                    assignment
                    for assignment in self.global_assignments
                    if (
                        os.path.normpath(self.mask_files[assignment[0]]),
                        os.path.normpath(self.img_files[assignment[1]]),
                    ) in self.global_excluded_pairs
                ]
                if reused_assignments:
                    raise RuntimeError(
                        f'Global assignment reused {len(reused_assignments)} excluded pairs'
                    )
                self.global_assignments.sort(key=lambda assignment: assignment[2])
                print(
                    f'Global one-to-one structure matching assigned {len(self.global_assignments)} pairs '
                    f'from {len(valid_mask_indices)} valid masks and {len(self.img_files)} normal images.'
                )
        elif self.global_one_to_one:
            raise ValueError('global_one_to_one requires structure_match_top_k > 0')
        if self.global_assignments is not None:
            self.candidates_per_mask=1
        elif self.retrieval_candidates is not None and self.match_selection == "top":
            self.candidates_per_mask=min(self.normal_candidates_per_mask, self.structure_match_top_k, len(self.img_files))
        else:
            self.candidates_per_mask=1
        if set == "train":
            if self.global_assignments is not None:
                self._length = len(self.global_assignments) * repeats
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
        if self.global_assignments is not None:
            assignment_idx=i % len(self.global_assignments)
            idx, normal_idx, match_score=self.global_assignments[assignment_idx]
            candidate_rank=-1
            target_filename=self.img_files[normal_idx]
        else:
            sample_idx = i % (self.num_images * self.candidates_per_mask)
            if self.match_selection == "top" and self.retrieval_candidates is not None:
                defect_pos = sample_idx // self.candidates_per_mask
                candidate_rank = sample_idx % self.candidates_per_mask
            else:
                defect_pos = sample_idx % self.num_images
                candidate_rank = -1
            idx = self.defect_indices[defect_pos]
        source_filename = self.mask_files[idx]
        if self.global_assignments is not None:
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
        selected_crop_size = self.native_crop_size or self.size
        if self.adaptive_crop_sizes:
            selected_crop_size = adaptive_native_crop_size(
                mas, self.adaptive_crop_sizes, self.adaptive_crop_bbox_thresholds
            )
        if self.placement_search and self.native_patch and reference_filename:
            reference=np.asarray(Image.open(reference_filename).convert('RGB'))
            img, mas, placement_box, placement_score = find_best_native_patch_location(
                reference,
                img,
                mas,
                patch_size=selected_crop_size,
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
                img, mas, (left, top, right, bottom) = crop_native_patch_around_mask(
                    img, mas, selected_crop_size
                )
            example["crop_box"] = np.asarray([left, top, right, bottom], dtype=np.int64)
            example["source_path"] = target_filename
            example["mask_path"] = source_filename
            example["reference_path"] = reference_filename
            example["match_score"] = np.float32(match_score)
            example["candidate_rank"] = np.int64(candidate_rank)
            example["global_one_to_one"] = np.bool_(self.global_one_to_one)
            example["mask_area_pixels"] = np.int64(self.mask_stats[idx]['area_pixels'])
            example["mask_area_ratio"] = np.float32(self.mask_stats[idx]['area_ratio'])
            example["mask_bbox_size"] = np.asarray([
                self.mask_stats[idx]['bbox_width'], self.mask_stats[idx]['bbox_height']
            ], dtype=np.int64)
            example["placement_score"] = np.float32(placement_score)
            example["placement_search"] = np.bool_(placement_search_used)
            example["placement_search_requested"] = np.bool_(self.placement_search)
            example["registration_shift"] = np.asarray(registration_shift, dtype=np.int64)
            example["registration_score"] = np.float32(registration_score)
            example["source_size"] = np.asarray([image.size[0], image.size[1]], dtype=np.int64)
            example["selected_crop_size"] = np.int64(selected_crop_size)
            image = Image.fromarray(img)
            mask = Image.fromarray(mas)
            if image.size != (self.size, self.size):
                image = image.resize((self.size, self.size), resample=self.interpolation)
                mask = mask.resize((self.size, self.size), resample=RESAMPLING.NEAREST)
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

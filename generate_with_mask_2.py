import argparse, os, sys, glob, json
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from ldm.util import instantiate_from_config

from ldm.models.diffusion.ddim import DDIMSampler
from torch.utils.data import DataLoader

import torchvision
from torchvision import transforms
from torchvision.utils import save_image
from ldm.data.personalized import Positive_sample_with_generated_mask
import random

# Zero-argument defaults for the dedicated RTX 4090 server checkout.  This is
# intentionally similar to main.py: on the configured server you can run
# `python generate_with_mask_2.py` directly, and edit GENERATION_DEFAULTS below
# when you want to change validation/generation hyperparameters.
SERVER_PROJECT_ROOT = "/data2/autorepair/ruanzhifeng/wangkai/anomalydiffusion-master"
PROJECT_ROOT = SERVER_PROJECT_ROOT if os.path.abspath(os.path.dirname(__file__)) == SERVER_PROJECT_ROOT else os.path.abspath(os.path.dirname(__file__))
IS_CONFIGURED_SERVER = os.path.abspath(os.path.dirname(__file__)) == SERVER_PROJECT_ROOT
if IS_CONFIGURED_SERVER:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")

DEFAULT_MVTEC_V2 = os.path.join(PROJECT_ROOT, "data", "mvtec-ABCD1800")
DEFAULT_MVTEC = os.path.join(PROJECT_ROOT, "data", "mvtec")
DEFAULT_DATA_ROOT = DEFAULT_MVTEC_V2 if os.path.isdir(os.path.join(DEFAULT_MVTEC_V2, "pcb")) else DEFAULT_MVTEC
DEFAULT_BASE_CONFIG = os.path.join(PROJECT_ROOT, "configs", "latent-diffusion", "txt2img-1p4B-finetune-encoder+embedding.yaml")

GENERATION_DEFAULTS = {
    # Dataset / category.
    "data_root": DEFAULT_DATA_ROOT,
    "sample_name": "pcb",
    "anomaly_name": "ACT-C",

    # Model and config.  Keep this checkpoint matched with the config mode
    # (for example bgcond checkpoints require spatial_condition_mode=masked_image).
    "checkpoint_dir": os.path.join(PROJECT_ROOT, "logs", "anomaly-abcd1800-defectloss005-1000", "checkpoints"),
    "config": os.path.join(PROJECT_ROOT, "configs", "latent-diffusion", "anomalydiffusion-4090-abcd1800.yaml"),
    "base_config": DEFAULT_BASE_CONFIG,
    "actual_resume": os.path.join(PROJECT_ROOT, "models", "ldm", "text2img-large", "model.ckpt"),

    # Generation count / output.
    "batch_size": 1,
    "num_samples": 200,
    "resume": False,
    "max_empty_mask_skips": 1000,
    "output_root": os.path.join(PROJECT_ROOT, "generated_abcd1800_hungarian")
    if IS_CONFIGURED_SERVER else "generated_abcd1800_hungarian",

    # Mask-guided global assignment. Normal images are unique within each
    # Hungarian round and may be reused in later rounds for larger outputs.
    "native_patch": True,
    "shuffle_defects": True,
    "seed": 23,
    "mask_root": "./generated_mask",
    "hungarian_score_size": 24,
    "hungarian_reuse_penalty": 2.0,
    "small_sample_ratio": 1.0 / 3.0,
    "medium_sample_ratio": 1.0 / 3.0,
    "large_sample_ratio": 1.0 / 3.0,
    "small_area_threshold": 0.005,
    "large_area_threshold": 0.029,
    "size_bucket_mode": "quantile",
    "safe_bbox_max": 192,
    "safe_masks_only": True,
    "local_registration": True,
    "placement_search": True,
    "placement_stride": 16,

    # Sampling and blending.
    "preserve_background": True,
    "adaptive_mask": False,
    "ddim_steps": 200,
    "ddim_eta": 0.0,
    "autocast": False,
    "low_vram": False,
    "zero_es": False,

    # DefectFill-style Low-Fidelity Selection. Hungarian matching chooses the
    # normal-image/mask pair; LFS then chooses the strongest generated result
    # among multiple noise initializations for that fixed pair.
    "lfs_enabled": True,
    "lfs_candidates_small": 8,
    "lfs_candidates_medium": 4,
    "lfs_candidates_large": 4,
    "lfs_crop_padding": 16,
    "lfs_min_crop_size": 64,
    "lfs_min_score": 0.05,
}

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def lfs_candidate_count(defect_size, opt):
    """Return the size-aware number of candidates for one fixed pairing."""
    if not opt.lfs_enabled:
        return 1
    return {
        "small": opt.lfs_candidates_small,
        "medium": opt.lfs_candidates_medium,
        "large": opt.lfs_candidates_large,
    }.get(str(defect_size), 1)


def masked_lpips_scores(candidates, original, mask, lpips_model, padding=16, min_crop_size=64):
    """Measure candidate/original LPIPS only around the binary defect mask.

    Pixels outside the mask are replaced with the original before scoring. A
    padded mask crop prevents a tiny PCB defect from being diluted by the full
    256x256 image average used by the perceptual network.
    """
    if candidates.ndim != 4:
        raise ValueError(f"Expected KxCxHxW candidates, got {tuple(candidates.shape)}")
    # LPIPS weights are kept in fp32 even when diffusion autocast is enabled.
    candidates = candidates.float()
    mask = (mask > 0.5).to(dtype=candidates.dtype, device=candidates.device)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or mask.shape[0] != 1:
        raise ValueError(f"Expected a 1xHxW mask, got {tuple(mask.shape)}")

    ys, xs = torch.where(mask[0] > 0.5)
    if len(xs) == 0:
        raise ValueError("Cannot run LFS with an empty defect mask")
    height, width = mask.shape[-2:]
    left = max(0, int(xs.min()) - padding)
    right = min(width, int(xs.max()) + 1 + padding)
    top = max(0, int(ys.min()) - padding)
    bottom = min(height, int(ys.max()) + 1 + padding)

    original = original.to(dtype=candidates.dtype, device=candidates.device)
    original_batch = original.unsqueeze(0).expand(candidates.shape[0], -1, -1, -1)
    mask_batch = mask.unsqueeze(0).expand(candidates.shape[0], -1, -1, -1)
    masked_candidates = candidates * mask_batch + original_batch * (1.0 - mask_batch)
    candidate_crop = masked_candidates[:, :, top:bottom, left:right]
    original_crop = original_batch[:, :, top:bottom, left:right]

    crop_height, crop_width = candidate_crop.shape[-2:]
    scale = max(1.0, min_crop_size / max(1, min(crop_height, crop_width)))
    if scale > 1.0:
        target_size = (
            max(min_crop_size, int(round(crop_height * scale))),
            max(min_crop_size, int(round(crop_width * scale))),
        )
        candidate_crop = F.interpolate(candidate_crop, size=target_size, mode="bilinear", align_corners=False)
        original_crop = F.interpolate(original_crop, size=target_size, mode="bilinear", align_corners=False)

    scores = lpips_model(candidate_crop.contiguous(), original_crop.contiguous())
    return scores.reshape(scores.shape[0], -1).mean(dim=1)


def _numeric_output_indices(directory, suffixes):
    """Return numeric output stems in one generated-data directory."""
    indices = set()
    if not os.path.isdir(directory):
        return indices
    for filename in os.listdir(directory):
        stem, suffix = os.path.splitext(filename)
        if stem.isdigit() and suffix.lower() in suffixes:
            indices.add(int(stem))
    return indices


def completed_output_count(save_dir, require_raw_image):
    """Validate an interrupted run and return its contiguous completed count."""
    image_suffixes = {'.jpg', '.jpeg', '.png'}
    required = {
        'image': _numeric_output_indices(os.path.join(save_dir, 'image'), image_suffixes),
        'mask': _numeric_output_indices(os.path.join(save_dir, 'mask'), image_suffixes),
        'image-mask': _numeric_output_indices(os.path.join(save_dir, 'image-mask'), image_suffixes),
        'ori': _numeric_output_indices(os.path.join(save_dir, 'ori'), image_suffixes),
        'recon': _numeric_output_indices(os.path.join(save_dir, 'recon'), image_suffixes),
        'metadata': _numeric_output_indices(os.path.join(save_dir, 'metadata'), {'.json'}),
    }
    if require_raw_image:
        required['raw-image'] = _numeric_output_indices(
            os.path.join(save_dir, 'raw-image'), image_suffixes
        )
    all_indices = set().union(*required.values())
    if not all_indices:
        return 0
    completed = set.intersection(*required.values())
    partial = all_indices - completed
    if partial:
        counts = {name: len(indices) for name, indices in required.items()}
        raise RuntimeError(
            f"Cannot resume because partial output indices exist: {sorted(partial)[:20]}; "
            f"directory counts={counts}"
        )
    expected = set(range(max(completed) + 1))
    if completed != expected:
        missing = sorted(expected - completed)
        raise RuntimeError(
            f"Cannot resume non-contiguous outputs; missing indices: {missing[:20]}"
        )
    return len(completed)


def _canonical_pair_path(path):
    return os.path.realpath(os.path.abspath(os.path.normpath(str(path))))


def _pair_key(normal_source, mask_source):
    return (_canonical_pair_path(normal_source), _canonical_pair_path(mask_source))


def target_size_quotas(total_samples, ratios):
    names = ('small', 'medium', 'large')
    values = np.asarray([float(ratios[name]) for name in names], dtype=np.float64)
    if np.any(values < 0) or not np.isclose(values.sum(), 1.0, atol=1e-6):
        raise ValueError(
            f"small/medium/large ratios must be non-negative and sum to 1, got {values.tolist()}"
        )
    exact = values * int(total_samples)
    quotas = np.floor(exact).astype(np.int64)
    remaining = int(total_samples) - int(quotas.sum())
    order = np.argsort(-(exact - quotas), kind='stable')
    for index in order[:remaining]:
        quotas[index] += 1
    return {name: int(quotas[index]) for index, name in enumerate(names)}


def load_completed_pair_state(save_dir, completed_count):
    used_pairs = set()
    size_counts = {'small': 0, 'medium': 0, 'large': 0}
    for output_index in range(completed_count):
        metadata_path = os.path.join(save_dir, 'metadata', f'{output_index}.json')
        with open(metadata_path, 'r', encoding='utf-8') as handle:
            metadata = json.load(handle)
        normal_source = metadata.get('normal_source')
        mask_source = metadata.get('mask_source')
        if not normal_source or not mask_source:
            raise RuntimeError(
                f"Cannot resume uniquely: missing normal_source/mask_source in {metadata_path}"
            )
        key = _pair_key(normal_source, mask_source)
        if key in used_pairs:
            raise RuntimeError(
                f"Existing outputs already contain a duplicate normal+mask pair at {metadata_path}"
            )
        used_pairs.add(key)
        defect_size = str(metadata.get('defect_size', 'unassigned'))
        if defect_size not in size_counts:
            raise RuntimeError(
                f"Cannot restore size quota from defect_size={defect_size!r} in {metadata_path}"
            )
        size_counts[defect_size] += 1
    return used_pairs, size_counts


def record_empty_mask_skip(save_dir, pool_round, batch_index, item_index, batch):
    def batch_value(name):
        value = batch.get(name)
        if value is None:
            return None
        try:
            selected = value[item_index]
        except (IndexError, KeyError, TypeError):
            return str(value)
        if torch.is_tensor(selected):
            selected = selected.detach().cpu().tolist()
        return selected

    record = {
        'pool_round': pool_round,
        'batch_index': batch_index,
        'item_index': item_index,
        'reason': 'empty_defect_mask',
        'normal_source': batch_value('source_path'),
        'mask_source': batch_value('mask_path'),
        'reference_defect': batch_value('reference_path'),
    }
    log_path = os.path.join(save_dir, 'skipped_empty_masks.jsonl')
    with open(log_path, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')


def record_lfs_visibility_skip(save_dir, pool_round, batch_index, item_index,
                               batch, scores, threshold):
    """Record a mask rejected because every LFS candidate was too weak."""
    def batch_value(name):
        value = batch.get(name)
        if value is None:
            return None
        try:
            selected = value[item_index]
        except (IndexError, KeyError, TypeError):
            return str(value)
        if torch.is_tensor(selected):
            selected = selected.detach().cpu().tolist()
        return selected

    record = {
        'pool_round': pool_round,
        'batch_index': batch_index,
        'item_index': item_index,
        'reason': 'lfs_below_visibility_threshold',
        'threshold': float(threshold),
        'best_score': float(max(scores)),
        'lfs_scores': [float(score) for score in scores],
        'defect_size': batch_value('defect_size'),
        'mask_area_pixels': batch_value('mask_area_pixels'),
        'mask_bbox_width': batch_value('mask_bbox_width'),
        'mask_bbox_height': batch_value('mask_bbox_height'),
        'normal_source': batch_value('source_path'),
        'mask_source': batch_value('mask_path'),
        'reference_defect': batch_value('reference_path'),
    }
    log_path = os.path.join(save_dir, 'skipped_lfs_visibility.jsonl')
    with open(log_path, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')


def load_model_from_config(config, ckpt, verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    sd = pl_sd["state_dict"]
    config.model.params.pop("ckpt_path", None)
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False, assign=True)
    del sd, pl_sd
    if len(m) > 0 and verbose:
        print("missing keys:")
        print(m)
    if len(u) > 0 and verbose:
        print("unexpected keys:")
        print(u)

    return model

def make_batch(image, mask, device):
    image = np.array(Image.open(image).convert("RGB"))
    image = image.astype(np.float32)/255.0
    image = image[None].transpose(0,3,1,2)
    image = torch.from_numpy(image).to(device)*2-1
    mask = np.array(Image.open(mask).convert("L"))
    mask = mask.astype(np.float32)/255.0
    mask = mask[None]
    mask[mask < 0.5] = 0
    mask[mask >= 0.5] = 1
    mask = torch.from_numpy(mask).to(device)
    print(image.shape, mask.shape)
    batch = {"image": image, "mask": mask,}
    return batch
def log_local( images,masked_img, cnt,sample_name,sample_name2,anomaly_name,ori_img=None,sub_dir=None):
    root='test-results/%s'%sub_dir
    for k in images:
        N = images[k].shape[0]
        images[k] = images[k][:N]
        if isinstance(images[k], torch.Tensor):
            images[k] = images[k].detach().cpu()
            images[k] = torch.clamp(images[k], -1., 1.)
    resize = transforms.Resize(images['samples_inpainting'].size(-1))
    for k in images:
        continue
        if k in ['samples_inpainting','mask']:
            grid = torchvision.utils.make_grid(images[k], nrow=4)
            grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
            grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
            grid = grid.numpy()
            grid = (grid * 255).astype(np.uint8)
            filename = "{}-{}-{}-{:02}-2out-{}.jpg".format(sample_name,sample_name2,anomaly_name,cnt,k[:4])
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(grid).save(path)
    #masked_img=resize(masked_img)
    # filename = "{}-{}-{}-{:02}-0mask.jpg".format(sample_name,sample_name2,anomaly_name,cnt)
    # path = os.path.join(root, filename)
    # save_image(masked_img,path,nrow=masked_img.size(0))
    if ori_img is not None:
        ori_img=torch.cat([ori_img,images['samples_inpainting']],dim=0)
        ori_img = resize(ori_img)
        filename = "{}-{}-{}-{:02}-1ori.jpg".format(sample_name, sample_name2, anomaly_name, cnt)
        path = os.path.join(root, filename)
        save_image((ori_img+1)/2, path, nrow=masked_img.size(0))

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        default=GENERATION_DEFAULTS["data_root"],
        required=not IS_CONFIGURED_SERVER,
    )
    parser.add_argument(
        "--sample_name",
        default=GENERATION_DEFAULTS["sample_name"],
    )
    parser.add_argument(
        "--anomaly_name",
        default=GENERATION_DEFAULTS["anomaly_name"],
    )
    parser.add_argument(
        "--adaptive_mask",
        action=argparse.BooleanOptionalAction, default=GENERATION_DEFAULTS["adaptive_mask"],
        help='whether use adaptive attention reweighting',
    )
    parser.add_argument("--batch_size", type=int, default=GENERATION_DEFAULTS["batch_size"])
    parser.add_argument("--num_samples", type=int, default=GENERATION_DEFAULTS["num_samples"])
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=GENERATION_DEFAULTS["resume"],
        help="continue a contiguous interrupted run in output_root up to num_samples",
    )
    parser.add_argument(
        "--max_empty_mask_skips",
        type=int,
        default=GENERATION_DEFAULTS["max_empty_mask_skips"],
        help="abort only after this many empty input masks have been skipped",
    )
    parser.add_argument(
        "--preserve_background",
        action=argparse.BooleanOptionalAction,
        default=GENERATION_DEFAULTS["preserve_background"],
        help="copy pixels outside the white mask from the normal input image",
    )
    parser.add_argument(
        "--native_patch",
        action=argparse.BooleanOptionalAction,
        default=GENERATION_DEFAULTS["native_patch"],
        help="generate on a native-resolution 256x256 crop around the mask and paste it back",
    )
    parser.add_argument("--checkpoint_dir", type=str,
                        default=GENERATION_DEFAULTS["checkpoint_dir"],
                        help="directory containing spatial_encoder.pt and embeddings.pt")
    parser.add_argument(
        "--config",
        default=GENERATION_DEFAULTS["config"],
        help="training override config; its spatial encoder must match the checkpoint",
    )
    parser.add_argument(
        "--base_config",
        default=GENERATION_DEFAULTS["base_config"],
        help="base latent-diffusion config",
    )
    parser.add_argument("--actual_resume", type=str,
                        default=GENERATION_DEFAULTS["actual_resume"],
                        help="base text2img model checkpoint")
    parser.add_argument("--shuffle_defects", action=argparse.BooleanOptionalAction, default=GENERATION_DEFAULTS["shuffle_defects"],
                        help="shuffle defect masks before pairing with normal candidates")
    parser.add_argument("--seed", type=int, default=GENERATION_DEFAULTS["seed"],
                        help="seed used for deterministic defect shuffling")
    parser.add_argument("--mask_root", type=str, default=GENERATION_DEFAULTS["mask_root"],
                        help="root containing generated masks; falls back to data_root ground_truth if missing")
    parser.add_argument("--hungarian_score_size", type=int, default=GENERATION_DEFAULTS["hungarian_score_size"],
                        help="descriptor side length used by mask-guided Hungarian retrieval")
    parser.add_argument("--hungarian_reuse_penalty", type=float, default=GENERATION_DEFAULTS["hungarian_reuse_penalty"],
                        help="penalty for reusing the same mask-normal pair in later assignment rounds")
    parser.add_argument("--small_sample_ratio", type=float, default=GENERATION_DEFAULTS["small_sample_ratio"],
                        help="target share of generated small defects")
    parser.add_argument("--medium_sample_ratio", type=float, default=GENERATION_DEFAULTS["medium_sample_ratio"],
                        help="target share of generated medium defects")
    parser.add_argument("--large_sample_ratio", type=float, default=GENERATION_DEFAULTS["large_sample_ratio"],
                        help="target share of generated large defects")
    parser.add_argument("--small_area_threshold", type=float, default=GENERATION_DEFAULTS["small_area_threshold"],
                        help="maximum full-image mask area ratio classified as small")
    parser.add_argument("--large_area_threshold", type=float, default=GENERATION_DEFAULTS["large_area_threshold"],
                        help="mask area ratios above this value are classified as large")
    parser.add_argument(
        "--size_bucket_mode",
        choices=("quantile", "thresholds"),
        default=GENERATION_DEFAULTS["size_bucket_mode"],
        help=(
            "quantile ranks the mask library and splits it into equal thirds; "
            "thresholds uses the archived fixed area-ratio boundaries"
        ),
    )
    parser.add_argument("--safe_bbox_max", type=int, default=GENERATION_DEFAULTS["safe_bbox_max"],
                        help="maximum mask bounding-box side considered safe inside a 256 patch")
    parser.add_argument(
        "--safe_masks_only",
        action=argparse.BooleanOptionalAction,
        default=GENERATION_DEFAULTS["safe_masks_only"],
        help="exclude masks whose bounding box exceeds --safe_bbox_max",
    )
    parser.add_argument("--local_registration", action=argparse.BooleanOptionalAction, default=GENERATION_DEFAULTS["local_registration"],
                        help="align the mask to the selected normal image with a small translation")
    parser.add_argument("--placement_search", action=argparse.BooleanOptionalAction, default=GENERATION_DEFAULTS["placement_search"],
                        help="slide the defect context over the selected normal image and use the best local patch")
    parser.add_argument("--placement_stride", type=int, default=GENERATION_DEFAULTS["placement_stride"],
                        help="stride in pixels for local placement search; smaller is better but slower")
    parser.add_argument("--output_root", type=str, default=GENERATION_DEFAULTS["output_root"],
                        help="optional output root; an improved-mode directory is selected automatically")
    parser.add_argument("--ddim_steps", type=int, default=GENERATION_DEFAULTS["ddim_steps"],
                        help="number of DDIM sampling steps used for inpainting")
    parser.add_argument("--ddim_eta", type=float, default=GENERATION_DEFAULTS["ddim_eta"],
                        help="DDIM eta; 0 is deterministic and usually cleaner for defect pasting")
    parser.add_argument("--autocast", action=argparse.BooleanOptionalAction, default=GENERATION_DEFAULTS["autocast"],
                        help="use CUDA autocast during generation; disabled by default to avoid fp16 artifacts")
    parser.add_argument("--low_vram", action=argparse.BooleanOptionalAction, default=GENERATION_DEFAULTS["low_vram"],
                        help="enable the project's low-VRAM mode during generation")
    parser.add_argument(
        "--zero_es",
        action=argparse.BooleanOptionalAction,
        default=GENERATION_DEFAULTS["zero_es"],
        help="replace every spatial-encoder token with zero while preserving learned EA tokens",
    )
    parser.add_argument("--unet_attention_lora_ckpt", type=str, default="",
                        help="full U-Net Attention LoRA checkpoint produced by G1")
    parser.add_argument("--unet_attention_lora_rank", type=int, default=8)
    parser.add_argument("--unet_attention_lora_alpha", type=float, default=16.0)
    parser.add_argument("--lfs_enabled", action=argparse.BooleanOptionalAction,
                        default=GENERATION_DEFAULTS["lfs_enabled"],
                        help="select the highest masked-region LPIPS candidate for each Hungarian pair")
    parser.add_argument("--lfs_candidates_small", type=int, default=GENERATION_DEFAULTS["lfs_candidates_small"],
                        help="number of generation candidates for each small defect")
    parser.add_argument("--lfs_candidates_medium", type=int, default=GENERATION_DEFAULTS["lfs_candidates_medium"],
                        help="number of generation candidates for each medium defect")
    parser.add_argument("--lfs_candidates_large", type=int, default=GENERATION_DEFAULTS["lfs_candidates_large"],
                        help="number of generation candidates for each large defect")
    parser.add_argument("--lfs_crop_padding", type=int, default=GENERATION_DEFAULTS["lfs_crop_padding"],
                        help="pixels of normal context included around the mask for LPIPS scoring")
    parser.add_argument("--lfs_min_crop_size", type=int, default=GENERATION_DEFAULTS["lfs_min_crop_size"],
                        help="minimum short side passed to LPIPS after cropping around a tiny mask")
    parser.add_argument(
        "--lfs_min_score",
        type=float,
        default=GENERATION_DEFAULTS["lfs_min_score"],
        help="reject the entire mask when its best masked-LPIPS candidate is below this value",
    )

    # setup_seed(42)
    opt = parser.parse_args()
    for name in ("lfs_candidates_small", "lfs_candidates_medium", "lfs_candidates_large"):
        if getattr(opt, name) < 1:
            parser.error(f"--{name} must be at least 1")
    if opt.lfs_crop_padding < 0:
        parser.error("--lfs_crop_padding must be non-negative")
    if opt.lfs_min_crop_size < 1:
        parser.error("--lfs_min_crop_size must be at least 1")
    if opt.lfs_min_score < 0:
        parser.error("--lfs_min_score must be non-negative")
    if opt.max_empty_mask_skips < 1:
        parser.error("--max_empty_mask_skips must be at least 1")
    if opt.resume and opt.batch_size != 1:
        parser.error("--resume currently requires --batch_size 1 for exact pairing continuation")
    setup_seed(opt.seed)
    required_checkpoints = [
        os.path.join(opt.checkpoint_dir, 'spatial_encoder.pt'),
        os.path.join(opt.checkpoint_dir, 'embeddings.pt'),
    ]
    missing_checkpoints = [path for path in required_checkpoints if not os.path.isfile(path)]
    if missing_checkpoints:
        parser.error(
            "trained anomaly checkpoint is incomplete; missing: "
            + ", ".join(missing_checkpoints)
            + ". Finish training first or pass the correct --checkpoint_dir."
        )
    if not os.path.isfile(opt.config):
        parser.error("generation config not found: " + opt.config)
    if not os.path.isfile(opt.base_config):
        parser.error("base generation config not found: " + opt.base_config)
    if not os.path.isfile(opt.actual_resume):
        parser.error("base checkpoint not found: " + opt.actual_resume)
    if opt.unet_attention_lora_ckpt and not os.path.isfile(opt.unet_attention_lora_ckpt):
        parser.error("U-Net Attention LoRA checkpoint not found: " + opt.unet_attention_lora_ckpt)
    if not os.path.isdir(opt.data_root):
        parser.error("data_root not found: " + opt.data_root)
    if IS_CONFIGURED_SERVER:
        print("#### Zero-argument RTX 4090 generation configuration #####")
        print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        print(f"data_root={opt.data_root}")
        print(f"sample/anomaly={opt.sample_name}/{opt.anomaly_name}")
        print(f"checkpoint_dir={opt.checkpoint_dir}")
        print(f"base_config={opt.base_config}")
        print(f"config={opt.config}")
        print(f"output_root={opt.output_root}")
        print(f"pairing=hungarian, samples:{opt.num_samples}, score_size:{opt.hungarian_score_size}, reuse_penalty:{opt.hungarian_reuse_penalty}, shuffle:{opt.shuffle_defects}")
        print(
            f"size_mix=small:{opt.small_sample_ratio}, medium:{opt.medium_sample_ratio}, "
            f"large:{opt.large_sample_ratio}; bucket_mode:{opt.size_bucket_mode}; "
            f"thresholds:{opt.small_area_threshold}/{opt.large_area_threshold}"
        )
        print(f"mask_root={opt.mask_root}")
        print(f"placement_search={opt.placement_search}, placement_stride={opt.placement_stride}, local_registration={opt.local_registration}")
        print(f"sampling=ddim_steps:{opt.ddim_steps}, ddim_eta:{opt.ddim_eta}, autocast:{opt.autocast}, low_vram:{opt.low_vram}, zero_es:{opt.zero_es}")
        print(
            f"lfs={opt.lfs_enabled}, candidates=small:{opt.lfs_candidates_small},"
            f"medium:{opt.lfs_candidates_medium},large:{opt.lfs_candidates_large},"
            f"crop_padding:{opt.lfs_crop_padding},min_score:{opt.lfs_min_score}"
        )
    config = OmegaConf.merge(
        OmegaConf.load(opt.base_config),
        OmegaConf.load(opt.config),
    )
    model = load_model_from_config(config, opt.actual_resume)
    if opt.low_vram:
        model.enable_low_vram()
    if opt.unet_attention_lora_ckpt:
        # Inject on CPU first so the following model.to(device) moves the newly
        # created adapters and the frozen base projections together.
        model.prepare_unet_attention_lora(
            rank=opt.unet_attention_lora_rank,
            alpha=opt.unet_attention_lora_alpha,
            dropout=0.0,
            learning_rate=2e-4,
            warmup_steps=0,
            checkpoint_path=opt.unet_attention_lora_ckpt,
            freeze_condition=True,
        )
        model.eval()
    sample_name=opt.sample_name
    anomaly_name=opt.anomaly_name
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    lfs_model = None
    if opt.lfs_enabled:
        try:
            from taming.modules.losses.lpips import LPIPS
            lfs_model = LPIPS().eval().to(device)
            for parameter in lfs_model.parameters():
                parameter.requires_grad_(False)
        except Exception as exc:
            raise RuntimeError(
                "LFS is enabled but the project's LPIPS model could not be loaded. "
                "Use --no-lfs_enabled to run the original single-candidate path."
            ) from exc
    sampler = DDIMSampler(model)
    model.prepare_spatial_encoder(optimze_together=True)
    ckpt = torch.load(os.path.join(opt.checkpoint_dir, 'spatial_encoder.pt'))
    model.embedding_manager.spatial_encoder_model.load_state_dict(ckpt)
    model.embedding_manager.load(os.path.join(opt.checkpoint_dir, 'embeddings.pt'))
    model.embedding_manager.zero_spatial_encoder_output = bool(opt.zero_es)
    if opt.zero_es:
        print("ES ablation enabled: spatial encoder tokens are replaced with zeros; EA remains active")
    def automatic_pair_batches():
        pair_pool_size = max(1, opt.num_samples)
        theoretical_pool_limit = None
        expansion_round = 0
        while True:
            print(
                f"Building Hungarian pair pool round {expansion_round}: "
                f"{pair_pool_size} assignments"
            )
            dataset = Positive_sample_with_generated_mask(
                opt.data_root, sample_name, anomaly_name, repeats=1, size=256, set='train',
                per_image_tokens=False, native_patch=opt.native_patch,
                local_registration=opt.local_registration,
                shuffle_defects=opt.shuffle_defects,
                seed=opt.seed,
                mask_root=opt.mask_root,
                hungarian_num_samples=pair_pool_size,
                hungarian_score_size=opt.hungarian_score_size,
                hungarian_reuse_penalty=opt.hungarian_reuse_penalty,
                size_stratified_hungarian=True,
                small_sample_ratio=opt.small_sample_ratio,
                medium_sample_ratio=opt.medium_sample_ratio,
                large_sample_ratio=opt.large_sample_ratio,
                small_area_threshold=opt.small_area_threshold,
                large_area_threshold=opt.large_area_threshold,
                size_bucket_mode=opt.size_bucket_mode,
                safe_bbox_max=opt.safe_bbox_max,
                safe_masks_only=opt.safe_masks_only,
                placement_search=opt.placement_search,
                placement_stride=opt.placement_stride,
            )
            if theoretical_pool_limit is None:
                ratios = {
                    'small': float(opt.small_sample_ratio),
                    'medium': float(opt.medium_sample_ratio),
                    'large': float(opt.large_sample_ratio),
                }
                normal_count = len(dataset.img_files)
                mask_counts = {
                    name: sum(
                        record['size_bucket'] == name
                        and (not opt.safe_masks_only or record['generation_safe'])
                        for record in dataset.mask_size_records
                    )
                    for name in ratios
                }
                pair_capacities = {
                    name: mask_counts[name] * normal_count for name in ratios
                }
                active_limits = [
                    int(pair_capacities[name] // ratios[name])
                    for name in ratios if ratios[name] > 0
                ]
                theoretical_pool_limit = max(opt.num_samples, min(active_limits))
                requested_quotas = target_size_quotas(opt.num_samples, ratios)
                impossible = {
                    name: (requested_quotas[name], pair_capacities[name])
                    for name in ratios
                    if requested_quotas[name] > pair_capacities[name]
                }
                if impossible:
                    raise RuntimeError(
                        f"Requested size quotas exceed unique normal+mask capacity: {impossible}"
                    )
                print(
                    f"Unique pair capacities by size: {pair_capacities}; "
                    f"automatic pool limit={theoretical_pool_limit}"
                )
            dataloader = DataLoader(
                dataset, batch_size=opt.batch_size, shuffle=False,
                drop_last=False, num_workers=0
            )
            for batch_index, batch in enumerate(dataloader):
                yield expansion_round, pair_pool_size, batch_index, batch
            if pair_pool_size >= theoretical_pool_limit:
                return
            next_pool_size = min(theoretical_pool_limit, pair_pool_size * 2)
            if next_pool_size <= pair_pool_size:
                return
            pair_pool_size = next_pool_size
            expansion_round += 1
    if opt.output_root:
        output_root = opt.output_root
    elif opt.local_registration:
        output_root = 'generated_dataset_hungarian'
    else:
        output_root = 'generated_dataset_native' if opt.native_patch else 'generated_dataset'
    save_dir = '%s/%s/%s' % (output_root, sample_name, anomaly_name)
    output_ext = 'png' if opt.native_patch else 'jpg'
    os.makedirs(save_dir,exist_ok=True)
    os.makedirs(os.path.join(save_dir,'image'), exist_ok=True)
    if opt.preserve_background or opt.native_patch:
        os.makedirs(os.path.join(save_dir, 'raw-image'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'mask'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'image-mask'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'ori'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'recon'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'metadata'), exist_ok=True)
    existing_count = completed_output_count(
        save_dir, require_raw_image=opt.preserve_background or opt.native_patch
    )
    if existing_count and not opt.resume:
        raise FileExistsError(
            f"Output directory already contains {existing_count} complete samples: {save_dir}. "
            "Use --resume to continue or choose a new --output_root."
        )
    if existing_count > opt.num_samples:
        raise ValueError(
            f"Existing complete sample count {existing_count} exceeds --num_samples {opt.num_samples}"
        )
    if existing_count == opt.num_samples:
        print(f"Generation already complete: {existing_count}/{opt.num_samples} samples in {save_dir}")
        sys.exit(0)
    used_pairs, accepted_size_counts = load_completed_pair_state(save_dir, existing_count)
    requested_size_quotas = target_size_quotas(
        opt.num_samples,
        {
            'small': opt.small_sample_ratio,
            'medium': opt.medium_sample_ratio,
            'large': opt.large_sample_ratio,
        },
    )
    exceeded_quotas = {
        name: (accepted_size_counts[name], requested_size_quotas[name])
        for name in requested_size_quotas
        if accepted_size_counts[name] > requested_size_quotas[name]
    }
    if exceeded_quotas:
        raise RuntimeError(
            f"Existing outputs already exceed requested size quotas: {exceeded_quotas}. "
            "Resume with the original sampling ratios."
        )
    cnt = existing_count
    empty_mask_skip_count = 0
    duplicate_pair_skip_count = 0
    filled_quota_skip_count = 0
    lfs_visibility_skip_count = 0
    rejected_mask_sources = set()
    if opt.resume:
        print(
            f"Resuming {save_dir}: {existing_count}/{opt.num_samples} complete; "
            f"used_unique_pairs={len(used_pairs)}, size_counts={accepted_size_counts}, "
            f"target_quotas={requested_size_quotas}."
        )
    with torch.no_grad():
        for expansion_round, pair_pool_size, idx, batch in automatic_pair_batches():
                if cnt >= opt.num_samples:
                    print(f"Generation complete: {cnt}/{opt.num_samples} samples in {save_dir}")
                    sys.exit(0)
                with model.ema_scope():
                    mask=batch['mask'].cpu()
                    ori_images=batch['image'].permute(0,3,1,2)
                    nonempty_items = [
                        item_index
                        for item_index in range(len(mask))
                        if bool(torch.any(mask[item_index] > 0.5))
                    ]
                    empty_items = sorted(set(range(len(mask))) - set(nonempty_items))
                    for item_index in empty_items:
                        empty_mask_skip_count += 1
                        record_empty_mask_skip(
                            save_dir, expansion_round, idx, item_index, batch
                        )
                        print(
                            f"WARNING: skipped empty defect mask at pool_round={expansion_round}, "
                            f"batch={idx}, "
                            f"item={item_index}; total_empty_skips={empty_mask_skip_count}"
                        )
                    if empty_mask_skip_count > opt.max_empty_mask_skips:
                        raise RuntimeError(
                            f"Exceeded --max_empty_mask_skips={opt.max_empty_mask_skips}; "
                            f"see {os.path.join(save_dir, 'skipped_empty_masks.jsonl')}"
                        )
                    if not nonempty_items:
                        continue
                    defect_sizes = batch.get('defect_size', ['unassigned'] * len(mask))
                    pair_keys_by_item = {}
                    eligible_items = []
                    pending_pair_keys = set()
                    pending_size_counts = dict(accepted_size_counts)
                    for item_index in nonempty_items:
                        normal_source = batch.get('source_path', [''])[item_index]
                        mask_source = batch.get('mask_path', [''])[item_index]
                        canonical_mask_source = _canonical_pair_path(mask_source)
                        if canonical_mask_source in rejected_mask_sources:
                            continue
                        key = _pair_key(normal_source, mask_source)
                        pair_keys_by_item[item_index] = key
                        if key in used_pairs or key in pending_pair_keys:
                            duplicate_pair_skip_count += 1
                            continue
                        defect_size = str(defect_sizes[item_index])
                        if defect_size not in requested_size_quotas:
                            raise RuntimeError(f"Unexpected defect_size={defect_size!r}")
                        if pending_size_counts[defect_size] >= requested_size_quotas[defect_size]:
                            filled_quota_skip_count += 1
                            continue
                        eligible_items.append(item_index)
                        pending_pair_keys.add(key)
                        pending_size_counts[defect_size] += 1
                    if not eligible_items:
                        continue
                    candidate_counts = [lfs_candidate_count(size, opt) for size in defect_sizes]
                    max_candidate_count = max(candidate_counts)
                    candidate_runs = []
                    recon_image = None
                    for candidate_index in range(max_candidate_count):
                        with torch.autocast(
                            device_type="cuda",
                            dtype=torch.float16,
                            enabled=opt.autocast and device.type == "cuda",
                        ):
                            images = model.log_images(
                                batch,
                                sample=False,
                                inpaint=True,
                                unconditional_only=True,
                                adaptive_mask=opt.adaptive_mask,
                                ddim_steps=opt.ddim_steps,
                                ddim_eta=opt.ddim_eta,
                            )
                        candidate_runs.append(images['samples_inpainting'].detach().cpu())
                        if recon_image is None:
                            recon_image = images['reconstruction'].detach().cpu()
                    for i in eligible_items:
                        candidate_count = candidate_counts[i]
                        candidates = torch.stack(
                            [candidate_runs[j][i] for j in range(candidate_count)], dim=0
                        )
                        if opt.lfs_enabled:
                            lfs_scores_tensor = masked_lpips_scores(
                                candidates.to(device),
                                ori_images[i].to(device),
                                mask[i].to(device),
                                lfs_model,
                                padding=opt.lfs_crop_padding,
                                min_crop_size=opt.lfs_min_crop_size,
                            ).detach().cpu()
                            selected_candidate = int(torch.argmax(lfs_scores_tensor).item())
                            lfs_scores = [float(score) for score in lfs_scores_tensor.tolist()]
                            selected_lfs_score = lfs_scores[selected_candidate]
                        else:
                            selected_candidate = 0
                            lfs_scores = None
                            selected_lfs_score = None
                        if (
                            opt.lfs_enabled
                            and selected_lfs_score < opt.lfs_min_score
                        ):
                            mask_source = batch.get('mask_path', [''])[i]
                            rejected_mask_sources.add(_canonical_pair_path(mask_source))
                            lfs_visibility_skip_count += 1
                            record_lfs_visibility_skip(
                                save_dir,
                                expansion_round,
                                idx,
                                i,
                                batch,
                                lfs_scores,
                                opt.lfs_min_score,
                            )
                            print(
                                f"WARNING: rejected low-visibility mask {mask_source}: "
                                f"best_lfs={selected_lfs_score:.6f} < "
                                f"threshold={opt.lfs_min_score:.6f}; "
                                f"total_lfs_rejections={lfs_visibility_skip_count}"
                            )
                            continue
                        generated = candidates[selected_candidate]
                        if opt.preserve_background or opt.native_patch:
                            # Diffusion/VAE reconstruction can change the whole image slightly.
                            # Keep only the synthesized pixels inside the existing defect mask.
                            binary_mask = mask[i].to(generated.dtype).unsqueeze(0)
                            composed = generated * binary_mask + ori_images[i] * (1.0 - binary_mask)
                            save_image((generated + 1) / 2,
                                       os.path.join(save_dir, 'raw-image', '%d.%s' % (cnt, output_ext)), normalize=False)
                        else:
                            composed = generated
                        if opt.native_patch:
                            left, top, right, bottom = [int(v) for v in batch['crop_box'][i].tolist()]
                            full_pil = Image.open(batch['source_path'][i]).convert('RGB')
                            full_array = np.asarray(full_pil, dtype=np.uint8).copy()
                            full_ori = torch.from_numpy(full_array).permute(2, 0, 1).float() / 255.0
                            full_result = full_ori.clone()
                            full_result[:, top:bottom, left:right] = ((composed + 1) / 2).clamp(0, 1)
                            full_mask = torch.zeros((1, full_ori.shape[1], full_ori.shape[2]), dtype=mask.dtype)
                            full_mask[:, top:bottom, left:right] = mask[i].unsqueeze(0)
                            final_image = full_result
                            final_ori = full_ori
                            final_mask = full_mask
                        else:
                            final_image = (composed + 1) / 2
                            final_ori = (ori_images[i] + 1) / 2
                            final_mask = mask[i].unsqueeze(0)

                        save_image(final_image, os.path.join(save_dir, 'image', '%d.%s' % (cnt, output_ext)), normalize=False)
                        save_image(final_ori, os.path.join(save_dir, 'ori', '%d.%s' % (cnt, output_ext)), normalize=False)
                        save_image((recon_image[i]+1) / 2,
                                   os.path.join(save_dir, 'recon', '%d.%s' % (cnt, output_ext)), normalize=False)
                        save_image(final_mask, os.path.join(save_dir, 'mask', '%d.%s' % (cnt, output_ext)))
                        save_image(
                            torch.stack([final_image, final_mask.repeat(3, 1, 1)], dim=0),
                            os.path.join(save_dir, 'image-mask', '%d.%s' % (cnt, output_ext)),
                        )
                        metadata = {
                            'output_index': cnt,
                            'normal_source': batch.get('source_path', [''])[i],
                            'mask_source': batch.get('mask_path', [''])[i],
                            'reference_defect': batch.get('reference_path', [''])[i],
                            'hungarian_match_score': float(batch.get('match_score', torch.tensor([float('nan')]))[i]),
                            'registration_shift_xy': batch.get('registration_shift', torch.zeros((1, 2), dtype=torch.int64))[i].tolist(),
                            'registration_score': float(batch.get('registration_score', torch.tensor([float('nan')]))[i]),
                            'crop_box': batch.get('crop_box', torch.zeros((1, 4), dtype=torch.int64))[i].tolist(),
                            'matching': 'mask_guided_hungarian',
                            'assignment_round': int(batch.get('assignment_round', torch.tensor([-1]))[i]),
                            'shuffle_defects': opt.shuffle_defects,
                            'mask_root': opt.mask_root,
                            'placement_search': bool(batch.get('placement_search', torch.tensor([False]))[i]),
                            'placement_search_requested': bool(batch.get('placement_search_requested', torch.tensor([False]))[i]),
                            'placement_score': float(batch.get('placement_score', torch.tensor([float('nan')]))[i]),
                            'placement_stride': opt.placement_stride,
                            'hungarian_score_size': opt.hungarian_score_size,
                            'hungarian_reuse_penalty': opt.hungarian_reuse_penalty,
                            'defect_size': batch.get('defect_size', ['unassigned'])[i],
                            'mask_area_pixels': int(batch.get('mask_area_pixels', torch.tensor([-1]))[i]),
                            'mask_area_ratio': float(batch.get('mask_area_ratio', torch.tensor([float('nan')]))[i]),
                            'mask_bbox_width': int(batch.get('mask_bbox_width', torch.tensor([-1]))[i]),
                            'mask_bbox_height': int(batch.get('mask_bbox_height', torch.tensor([-1]))[i]),
                            'generation_safe': bool(batch.get('generation_safe', torch.tensor([False]))[i]),
                            'zero_es': bool(opt.zero_es),
                            'lfs_enabled': opt.lfs_enabled,
                            'lfs_metric': 'masked_lpips' if opt.lfs_enabled else None,
                            'lfs_candidate_count': candidate_count,
                            'lfs_selected_candidate': selected_candidate,
                            'lfs_selected_score': selected_lfs_score,
                            'lfs_scores': lfs_scores,
                            'lfs_crop_padding': opt.lfs_crop_padding,
                            'lfs_min_crop_size': opt.lfs_min_crop_size,
                            'unique_pair_enforced': True,
                            'pair_pool_size': pair_pool_size,
                        }
                        with open(os.path.join(save_dir, 'metadata', '%d.json' % cnt), 'w', encoding='utf-8') as f:
                            json.dump(metadata, f, ensure_ascii=False, indent=2)
                        used_pairs.add(pair_keys_by_item[i])
                        accepted_size_counts[str(defect_sizes[i])] += 1
                        cnt+=1
                        if cnt >= opt.num_samples:
                            break

    if cnt < opt.num_samples:
        raise RuntimeError(
            f"All theoretically available Hungarian pair pools were exhausted at "
            f"{cnt}/{opt.num_samples} unique outputs. "
            f"size_counts={accepted_size_counts}, target_quotas={requested_size_quotas}, "
            f"empty_mask_skips={empty_mask_skip_count}, "
            f"duplicate_pair_skips={duplicate_pair_skip_count}, "
            f"filled_quota_skips={filled_quota_skip_count}, "
            f"lfs_visibility_skips={lfs_visibility_skip_count}."
        )

#python generate_with_mask.py --sample_name=screw --anomaly_name=thread_side --adaptive_mask
#python generate_with_mask.py --sample_name=wood --anomaly_name=color --adaptive_mask

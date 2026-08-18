import argparse, os, sys, glob, json
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm
import numpy as np
import cv2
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
# `python generate_with_mask.py` directly, and edit GENERATION_DEFAULTS below
# when you want to change validation/generation hyperparameters.
SERVER_PROJECT_ROOT = "/data2/autorepair/ruanzhifeng/wangkai/anomalydiffusion-master"
PROJECT_ROOT = SERVER_PROJECT_ROOT if os.path.abspath(os.path.dirname(__file__)) == SERVER_PROJECT_ROOT else os.path.abspath(os.path.dirname(__file__))
IS_CONFIGURED_SERVER = os.path.abspath(os.path.dirname(__file__)) == SERVER_PROJECT_ROOT
if IS_CONFIGURED_SERVER:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")

DEFAULT_MVTEC_V2 = os.path.join(PROJECT_ROOT, "data", "mvtec_act_50x_actc")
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
    "checkpoint_dir": os.path.join(PROJECT_ROOT, "logs", "anomaly-4090-native-6000", "checkpoints"),
    "config": os.path.join(PROJECT_ROOT, "configs", "latent-diffusion", "anomalydiffusion-4090-native.yaml"),
    "base_config": DEFAULT_BASE_CONFIG,
    "actual_resume": os.path.join(PROJECT_ROOT, "models", "ldm", "text2img-large", "model.ckpt"),

    # Generation count / output.
    "batch_size": 1,
    "num_samples": 20,
    "output_root": os.path.join(PROJECT_ROOT, "generated_test_all", "act", "test3")
    if IS_CONFIGURED_SERVER else "generated_bgcond_top1",

    # Pairing logic: one defect mask -> the single best-matched normal image.
    "native_patch": True,
    "structure_match_top_k": 5,
    "match_selection": "top",
    "normal_candidates_per_mask": 1,
    "shuffle_defects": True,
    "seed": 23,
    "mask_root": "./generated_mask",
    "local_registration": True,
    "placement_search": True,
    "placement_stride": 16,

    # Sampling and blending.
    "preserve_background": True,
    "feather_pixels": 6,
    "feather_strength": 0.45,
    "min_defect_alpha": 0.80,
    "lab_color_match": False,
    "adaptive_mask": False,
    "ddim_steps": 200,
    "ddim_eta": 0.0,
    "autocast": False,
    "low_vram": False,
}

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def feather_mask_inward(mask, pixels, strength=0.35, min_alpha=0.80):
    """Create a conservative soft alpha ramp inside a binary mask.

    The old blend used a full inward ramp. For small defects that made most of
    the synthesized pixels semi-transparent, so defects looked pale/blurred.
    Here `strength` controls how much of that ramp is applied, while
    `min_alpha` keeps defect pixels visible even close to the boundary.
    """
    pixels = max(int(pixels), 0)
    mask = mask.clamp(0, 1)
    if pixels == 0:
        return mask
    current = mask.unsqueeze(0)
    alpha = torch.zeros_like(current)
    for _ in range(pixels):
        alpha = alpha + current
        current = 1.0 - F.max_pool2d(1.0 - current, kernel_size=3, stride=1, padding=1)
    ramp = (alpha / pixels).squeeze(0).clamp(0, 1)
    strength = float(np.clip(strength, 0.0, 1.0))
    min_alpha = float(np.clip(min_alpha, 0.0, 1.0))
    conservative = mask * ((1.0 - strength) + strength * ramp)
    if min_alpha > 0:
        conservative = torch.where(mask > 0, torch.maximum(conservative, mask * min_alpha), conservative)
    return conservative


def coordinate_lab_color(generated, original, mask, ring_pixels=12):
    """Match the generated patch color to the target using only a ring outside the mask."""
    gen_rgb = (((generated.float().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    ori_rgb = (((original.float().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    binary = (mask.numpy() > 0.5).astype(np.uint8)
    kernel_size = max(3, int(ring_pixels) * 2 + 1)
    ring = cv2.dilate(binary, np.ones((kernel_size, kernel_size), np.uint8)) > 0
    ring &= binary == 0
    if ring.sum() < 32:
        return generated
    gen_lab = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ori_lab = cv2.cvtColor(ori_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gen_mean, ori_mean = gen_lab[ring].mean(0), ori_lab[ring].mean(0)
    gen_std, ori_std = gen_lab[ring].std(0) + 1e-6, ori_lab[ring].std(0) + 1e-6
    scale = np.clip(ori_std / gen_std, 0.67, 1.5)
    corrected = (gen_lab - gen_mean) * scale + ori_mean
    corrected = cv2.cvtColor(np.clip(corrected, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return torch.from_numpy(corrected.copy()).permute(2, 0, 1).float() / 127.5 - 1.0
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
    parser.add_argument("--feather_pixels", type=int, default=GENERATION_DEFAULTS["feather_pixels"],
                        help="number of pixels used for inward edge blending")
    parser.add_argument("--feather_strength", type=float, default=GENERATION_DEFAULTS["feather_strength"],
                        help="blend strength for inward feathering; lower keeps defects more opaque")
    parser.add_argument("--min_defect_alpha", type=float, default=GENERATION_DEFAULTS["min_defect_alpha"],
                        help="minimum generated-pixel alpha inside the defect mask")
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
    parser.add_argument("--structure_match_top_k", type=int, default=GENERATION_DEFAULTS["structure_match_top_k"],
                        help="retrieve this many normal images by structure outside the mask")
    parser.add_argument("--match_selection", choices=["top", "random"], default=GENERATION_DEFAULTS["match_selection"],
                        help="choose the top ranked normal candidates deterministically or sample from top-k")
    parser.add_argument("--normal_candidates_per_mask", type=int, default=GENERATION_DEFAULTS["normal_candidates_per_mask"],
                        help="when --match_selection top, generate this many best normal matches for each mask")
    parser.add_argument("--shuffle_defects", action=argparse.BooleanOptionalAction, default=GENERATION_DEFAULTS["shuffle_defects"],
                        help="shuffle defect masks before pairing with normal candidates")
    parser.add_argument("--seed", type=int, default=GENERATION_DEFAULTS["seed"],
                        help="seed used for deterministic defect shuffling")
    parser.add_argument("--mask_root", type=str, default=GENERATION_DEFAULTS["mask_root"],
                        help="root containing generated masks; falls back to data_root ground_truth if missing")
    parser.add_argument("--local_registration", action=argparse.BooleanOptionalAction, default=GENERATION_DEFAULTS["local_registration"],
                        help="align the mask to the selected normal image with a small translation")
    parser.add_argument("--placement_search", action=argparse.BooleanOptionalAction, default=GENERATION_DEFAULTS["placement_search"],
                        help="slide the defect context over the selected normal image and use the best local patch")
    parser.add_argument("--placement_stride", type=int, default=GENERATION_DEFAULTS["placement_stride"],
                        help="stride in pixels for local placement search; smaller is better but slower")
    parser.add_argument("--lab_color_match", action=argparse.BooleanOptionalAction, default=GENERATION_DEFAULTS["lab_color_match"],
                        help="coordinate generated colors using the target ring outside the mask")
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

    # setup_seed(42)
    opt = parser.parse_args()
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
        print(f"pairing=top_k:{opt.structure_match_top_k}, selection:{opt.match_selection}, per_mask:{opt.normal_candidates_per_mask}, shuffle:{opt.shuffle_defects}")
        print(f"mask_root={opt.mask_root}")
        print(f"placement_search={opt.placement_search}, placement_stride={opt.placement_stride}, local_registration={opt.local_registration}")
        print(f"sampling=ddim_steps:{opt.ddim_steps}, ddim_eta:{opt.ddim_eta}, autocast:{opt.autocast}, low_vram:{opt.low_vram}")
    config = OmegaConf.merge(
        OmegaConf.load(opt.base_config),
        OmegaConf.load(opt.config),
    )
    model = load_model_from_config(config, opt.actual_resume)
    if opt.low_vram:
        model.enable_low_vram()
    sample_name=opt.sample_name
    anomaly_name=opt.anomaly_name
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    sampler = DDIMSampler(model)
    model.prepare_spatial_encoder(optimze_together=True)
    ckpt = torch.load(os.path.join(opt.checkpoint_dir, 'spatial_encoder.pt'))
    model.embedding_manager.spatial_encoder_model.load_state_dict(ckpt)
    model.embedding_manager.load(os.path.join(opt.checkpoint_dir, 'embeddings.pt'))
    dataset = Positive_sample_with_generated_mask(
        opt.data_root, sample_name, anomaly_name, repeats=1, size=256, set='train',
        per_image_tokens=False, native_patch=opt.native_patch,
        structure_match_top_k=opt.structure_match_top_k,
        local_registration=opt.local_registration,
        match_selection=opt.match_selection,
        normal_candidates_per_mask=opt.normal_candidates_per_mask,
        shuffle_defects=opt.shuffle_defects,
        seed=opt.seed,
        mask_root=opt.mask_root,
        placement_search=opt.placement_search,
        placement_stride=opt.placement_stride,
    )
    dataloader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=False, drop_last=True, num_workers=0)
    if opt.output_root:
        output_root = opt.output_root
    elif opt.structure_match_top_k or opt.local_registration or opt.lab_color_match:
        output_root = 'generated_dataset_matched'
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
    cnt=0
    with torch.no_grad():
        for epoch in range(1000):
            for idx, batch in enumerate(dataloader):
                if cnt >= opt.num_samples:
                    exit()
                with model.ema_scope():
                    mask=batch['mask'].cpu()
                    ori_images=batch['image'].permute(0,3,1,2)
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
                    imgs=images['samples_inpainting'].cpu()
                    recon_image=images['reconstruction']
                    for i in range(len(imgs)):
                        generated = imgs[i]
                        if opt.lab_color_match:
                            generated = coordinate_lab_color(generated, ori_images[i], mask[i])
                        if opt.preserve_background or opt.native_patch:
                            # Diffusion/VAE reconstruction can change the whole image slightly.
                            # Keep only the synthesized pixels inside the existing defect mask.
                            binary_mask = mask[i].to(generated.dtype).unsqueeze(0)
                            blend_mask = feather_mask_inward(
                                binary_mask,
                                opt.feather_pixels,
                                strength=opt.feather_strength,
                                min_alpha=opt.min_defect_alpha,
                            )
                            composed = generated * blend_mask + ori_images[i] * (1.0 - blend_mask)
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
                            'structure_match_score': float(batch.get('match_score', torch.tensor([float('nan')]))[i]),
                            'registration_shift_xy': batch.get('registration_shift', torch.zeros((1, 2), dtype=torch.int64))[i].tolist(),
                            'registration_score': float(batch.get('registration_score', torch.tensor([float('nan')]))[i]),
                            'crop_box': batch.get('crop_box', torch.zeros((1, 4), dtype=torch.int64))[i].tolist(),
                            'structure_match_top_k': opt.structure_match_top_k,
                            'match_selection': opt.match_selection,
                            'normal_candidates_per_mask': opt.normal_candidates_per_mask,
                            'candidate_rank': int(batch.get('candidate_rank', torch.tensor([-1]))[i]),
                            'shuffle_defects': opt.shuffle_defects,
                            'mask_root': opt.mask_root,
                            'placement_search': bool(batch.get('placement_search', torch.tensor([False]))[i]),
                            'placement_search_requested': bool(batch.get('placement_search_requested', torch.tensor([False]))[i]),
                            'placement_score': float(batch.get('placement_score', torch.tensor([float('nan')]))[i]),
                            'placement_stride': opt.placement_stride,
                            'lab_color_match': opt.lab_color_match,
                            'feather_pixels': opt.feather_pixels,
                            'feather_strength': opt.feather_strength,
                            'min_defect_alpha': opt.min_defect_alpha,
                        }
                        with open(os.path.join(save_dir, 'metadata', '%d.json' % cnt), 'w', encoding='utf-8') as f:
                            json.dump(metadata, f, ensure_ascii=False, indent=2)
                        cnt+=1
                        if cnt >= opt.num_samples:
                            break

#python generate_with_mask.py --sample_name=screw --anomaly_name=thread_side --adaptive_mask
#python generate_with_mask.py --sample_name=wood --anomaly_name=color --adaptive_mask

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
from torch.utils.data import DataLoader, Subset

import torchvision
from torchvision import transforms
from torchvision.utils import save_image
from ldm.data.personalized import Positive_sample_with_generated_mask
import random


def atomic_save_image(tensor, path, **kwargs):
    """Save an image without exposing a partially written final file."""
    path = os.path.abspath(path)
    root, filename = os.path.split(path)
    stem, extension = os.path.splitext(filename)
    temporary = os.path.join(root, f".{stem}.tmp-{os.getpid()}{extension}")
    try:
        save_image(tensor, temporary, **kwargs)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def contiguous_complete_outputs(save_dir, output_ext, include_raw_image):
    """Return the first index missing from the core resumable outputs.

    ``image-mask`` is an optional review artifact and may be manually filtered,
    so its gaps must not move the generation resume point backwards.
    """
    image_dirs = ["image", "mask", "ori", "recon"]
    if include_raw_image:
        image_dirs.append("raw-image")
    index_sets = []
    for directory in image_dirs:
        paths = glob.glob(os.path.join(save_dir, directory, f"*.{output_ext}"))
        index_sets.append({
            int(os.path.splitext(os.path.basename(path))[0])
            for path in paths
            if os.path.splitext(os.path.basename(path))[0].isdigit()
        })
    metadata_paths = glob.glob(os.path.join(save_dir, "metadata", "*.json"))
    index_sets.append({
        int(os.path.splitext(os.path.basename(path))[0])
        for path in metadata_paths
        if os.path.splitext(os.path.basename(path))[0].isdigit()
    })
    complete = set.intersection(*index_sets) if index_sets else set()
    next_index = 0
    while next_index in complete:
        next_index += 1
    return next_index

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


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
        required=True,
    )
    parser.add_argument(
        "--sample_name",
        default='capsule',
    )
    parser.add_argument(
        "--anomaly_name",
        default='crack',
    )
    parser.add_argument(
        "--adaptive_mask",
        action="store_true", default=False,
        help='whether use adaptive attention reweighting',
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument(
        "--preserve_background",
        action="store_true",
        default=False,
        help="copy pixels outside the white mask from the normal input image",
    )
    parser.add_argument(
        "--native_patch",
        action="store_true",
        default=False,
        help="generate on a native-resolution 256x256 crop around the mask and paste it back",
    )
    parser.add_argument(
        "--native_crop_size",
        type=int,
        default=0,
        help="physical source crop side resized to 256 for native-patch inference; 0 keeps 256",
    )
    parser.add_argument(
        "--adaptive_crop_sizes",
        type=int,
        nargs="+",
        default=None,
        help="physical source crop sizes selected by mask bbox, e.g. 64 128 256",
    )
    parser.add_argument(
        "--adaptive_crop_bbox_thresholds",
        type=int,
        nargs="+",
        default=None,
        help="inclusive bbox thresholds, one fewer than --adaptive_crop_sizes, e.g. 16 48",
    )
    parser.add_argument("--checkpoint_dir", type=str,
                        default="logs/anomaly-checkpoints/checkpoints",
                        help="directory containing spatial_encoder.pt and embeddings.pt")
    parser.add_argument("--checkpoint_step", type=int, default=None,
                        help="load the paired embeddings_gs-STEP.pt and spatial_encoder_gs-STEP.pt files")
    parser.add_argument(
        "--rgb_controlnet",
        action="store_true",
        default=False,
        help="load and use the RGB ControlNet stored with the anomaly checkpoint",
    )
    parser.add_argument(
        "--rgb_controlnet_path",
        type=str,
        default="",
        help="optional separate RGB ControlNet file; overrides the checkpoint-directory path",
    )
    parser.add_argument("--base_config", type=str,
                        default="configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml",
                        help="base latent-diffusion config")
    parser.add_argument("--config", type=str,
                        default="configs/latent-diffusion/anomalydiffusion-4090-native.yaml",
                        help="training override config; must match the selected checkpoint")
    parser.add_argument("--actual_resume", type=str,
                        default="models/ldm/text2img-large/model.ckpt",
                        help="base text-to-image model checkpoint")
    parser.add_argument("--mask_root", type=str, default="./generated_mask",
                        help="root containing SAMPLE/ANOMALY mask directories")
    parser.add_argument("--structure_match_top_k", type=int, default=0,
                        help="retrieve this many normal images by structure outside the mask")
    parser.add_argument("--match_selection", choices=["top", "random"], default="random",
                        help="select ranked normal candidates deterministically or sample from top-k")
    parser.add_argument("--normal_candidates_per_mask", type=int, default=1,
                        help="number of ranked normal candidates generated for each mask in top mode")
    parser.add_argument("--global_one_to_one", action="store_true", default=False,
                        help="globally assign unique masks to unique normal images by minimum total structure cost")
    parser.add_argument(
        "--global_exclude_metadata_dirs",
        nargs="*",
        default=None,
        help=(
            "metadata directories from earlier global-assignment batches; "
            "their normal_source/mask_source pairs are forbidden in this batch"
        ),
    )
    parser.add_argument("--max_mask_area_ratio", type=float, default=0.0,
                        help="discard masks above this image-area ratio; 0 disables filtering")
    parser.add_argument("--max_mask_bbox_side", type=int, default=0,
                        help="discard masks whose bounding-box width or height exceeds this value; 0 disables filtering")
    parser.add_argument("--shuffle_defects", action="store_true", default=False,
                        help="shuffle defect-mask order reproducibly using --seed")
    parser.add_argument("--local_registration", action="store_true", default=False,
                        help="align the mask to the selected normal image with a small translation")
    parser.add_argument("--placement_search", action="store_true", default=False,
                        help="search the selected normal image for the best local defect context")
    parser.add_argument("--placement_stride", type=int, default=16,
                        help="pixel stride for local placement search")
    parser.add_argument("--lab_color_match", action="store_true", default=False,
                        help="coordinate generated colors using the target ring outside the mask")
    parser.add_argument("--output_root", type=str, default="",
                        help="optional output root; an improved-mode directory is selected automatically")
    parser.add_argument(
        "--resume_output",
        action="store_true",
        help="continue after the last index complete across all output directories",
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed used for reproducible checkpoint comparisons")
    parser.add_argument("--ddim_steps", type=int, default=200,
                        help="number of DDIM inpainting steps")
    parser.add_argument("--ddim_eta", type=float, default=1.0,
                        help="DDIM eta; use 0 for deterministic sampling")
    parser.add_argument(
        "--full_precision",
        action="store_true",
        help="disable CUDA fp16 autocast during sampling and VAE decoding",
    )

    # setup_seed(42)
    opt = parser.parse_args()
    setup_seed(opt.seed)
    checkpoint_suffix = "" if opt.checkpoint_step is None else f"_gs-{opt.checkpoint_step}"
    spatial_encoder_path = os.path.join(opt.checkpoint_dir, f'spatial_encoder{checkpoint_suffix}.pt')
    embeddings_path = os.path.join(opt.checkpoint_dir, f'embeddings{checkpoint_suffix}.pt')
    attention_lora_path = os.path.join(opt.checkpoint_dir, f'attention_lora{checkpoint_suffix}.pt')
    rgb_controlnet_path = (
        opt.rgb_controlnet_path
        if opt.rgb_controlnet_path
        else os.path.join(opt.checkpoint_dir, f'rgb_controlnet{checkpoint_suffix}.pt')
    )
    required_checkpoints = [spatial_encoder_path, embeddings_path]
    if opt.rgb_controlnet:
        required_checkpoints.append(rgb_controlnet_path)
    missing_checkpoints = [path for path in required_checkpoints if not os.path.isfile(path)]
    if missing_checkpoints:
        parser.error(
            "trained anomaly checkpoint is incomplete; missing: "
            + ", ".join(missing_checkpoints)
            + ". Finish training first or pass the correct --checkpoint_dir."
        )
    for label, path in (("base config", opt.base_config), ("override config", opt.config),
                        ("base checkpoint", opt.actual_resume)):
        if not os.path.isfile(path):
            parser.error(f"{label} not found: {path}")
    config = OmegaConf.merge(
        OmegaConf.load(opt.base_config),
        OmegaConf.load(opt.config),
    )
    model = load_model_from_config(config, opt.actual_resume)
    model.enable_low_vram()
    sample_name=opt.sample_name
    anomaly_name=opt.anomaly_name
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    if opt.full_precision:
        model = model.float()
    sampler = DDIMSampler(model)
    model.prepare_spatial_encoder(optimze_together=True)
    if model.attention_lora_rank > 0:
        if not os.path.isfile(attention_lora_path):
            parser.error(f"trained attention LoRA checkpoint is missing: {attention_lora_path}")
        model.load_attention_lora(attention_lora_path)
    ckpt = torch.load(spatial_encoder_path)
    model.embedding_manager.spatial_encoder_model.load_state_dict(ckpt)
    model.embedding_manager.load(embeddings_path)
    if opt.rgb_controlnet:
        model.prepare_rgb_controlnet(train=False)
        model.load_rgb_controlnet(rgb_controlnet_path)
    dataset = Positive_sample_with_generated_mask(
        opt.data_root, sample_name, anomaly_name, repeats=1, size=256, set='train',
        per_image_tokens=False, native_patch=opt.native_patch,
        native_crop_size=opt.native_crop_size,
        adaptive_crop_sizes=opt.adaptive_crop_sizes,
        adaptive_crop_bbox_thresholds=opt.adaptive_crop_bbox_thresholds,
        mask_root=opt.mask_root,
        structure_match_top_k=opt.structure_match_top_k,
        local_registration=opt.local_registration,
        match_selection=opt.match_selection,
        normal_candidates_per_mask=opt.normal_candidates_per_mask,
        shuffle_defects=opt.shuffle_defects,
        seed=opt.seed,
        placement_search=opt.placement_search,
        placement_stride=opt.placement_stride,
        global_one_to_one=opt.global_one_to_one,
        global_exclude_metadata_dirs=opt.global_exclude_metadata_dirs,
        max_mask_area_ratio=opt.max_mask_area_ratio,
        max_mask_bbox_side=opt.max_mask_bbox_side,
    )
    if opt.global_one_to_one and opt.num_samples > len(dataset):
        parser.error(
            f"--num_samples={opt.num_samples} exceeds the {len(dataset)} unique global assignments; "
            "reduce num_samples or provide more eligible masks/normal images"
        )
    if opt.output_root:
        output_root = opt.output_root
    elif opt.structure_match_top_k or opt.local_registration or opt.placement_search or opt.lab_color_match:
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
    cnt = 0
    if opt.resume_output:
        cnt = contiguous_complete_outputs(
            save_dir,
            output_ext,
            include_raw_image=opt.preserve_background or opt.native_patch,
        )
        if opt.num_samples > len(dataset):
            parser.error(
                "--resume_output currently requires --num_samples to be no greater "
                "than the non-repeating dataset length"
            )
        print(f"Resuming output at index {cnt}/{opt.num_samples}.")
    if cnt > opt.num_samples:
        parser.error(
            f"resume index {cnt} exceeds --num_samples={opt.num_samples}"
        )
    inference_dataset = dataset
    if cnt:
        inference_dataset = Subset(dataset, range(cnt, len(dataset)))
    dataloader = DataLoader(
        inference_dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=0,
    )
    overall_progress = tqdm(
        total=opt.num_samples,
        initial=cnt,
        desc="Overall generation",
        unit="image",
        dynamic_ncols=True,
    )
    with torch.no_grad():
        for epoch in range(1000):
            for idx, batch in enumerate(dataloader):
                if cnt >= opt.num_samples:
                    break
                with model.ema_scope():
                    mask=batch['mask'].cpu()
                    ori_images=batch['image'].permute(0,3,1,2)
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=device.type == "cuda" and not opt.full_precision,
                    ):
                        images = model.log_images(
                            batch, sample=False, inpaint=True, unconditional_only=True,
                            adaptive_mask=opt.adaptive_mask,
                            ddim_steps=opt.ddim_steps, ddim_eta=opt.ddim_eta,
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
                            binary_mask = (mask[i].unsqueeze(0) > 0.5).to(generated.dtype)
                            composed = generated * binary_mask + ori_images[i] * (1.0 - binary_mask)
                            atomic_save_image(
                                (generated + 1) / 2,
                                os.path.join(save_dir, 'raw-image', '%d.%s' % (cnt, output_ext)),
                                normalize=False,
                            )
                        else:
                            composed = generated
                        if opt.native_patch:
                            left, top, right, bottom = [int(v) for v in batch['crop_box'][i].tolist()]
                            paste_height = bottom - top
                            paste_width = right - left
                            paste_patch = ((composed + 1) / 2).clamp(0, 1)
                            paste_mask = mask[i].unsqueeze(0)
                            if paste_patch.shape[-2:] != (paste_height, paste_width):
                                paste_patch = F.interpolate(
                                    paste_patch.unsqueeze(0),
                                    size=(paste_height, paste_width),
                                    mode='bilinear',
                                    align_corners=False,
                                ).squeeze(0)
                                paste_mask = F.interpolate(
                                    paste_mask.unsqueeze(0),
                                    size=(paste_height, paste_width),
                                    mode='nearest',
                                ).squeeze(0)
                            full_pil = Image.open(batch['source_path'][i]).convert('RGB')
                            full_array = np.asarray(full_pil, dtype=np.uint8).copy()
                            full_ori = torch.from_numpy(full_array).permute(2, 0, 1).float() / 255.0
                            full_result = full_ori.clone()
                            full_result[:, top:bottom, left:right] = paste_patch
                            full_mask = torch.zeros((1, full_ori.shape[1], full_ori.shape[2]), dtype=mask.dtype)
                            full_mask[:, top:bottom, left:right] = paste_mask
                            final_image = full_result
                            final_ori = full_ori
                            final_mask = full_mask
                        else:
                            final_image = (composed + 1) / 2
                            final_ori = (ori_images[i] + 1) / 2
                            final_mask = mask[i].unsqueeze(0)

                        atomic_save_image(
                            final_image,
                            os.path.join(save_dir, 'image', '%d.%s' % (cnt, output_ext)),
                            normalize=False,
                        )
                        atomic_save_image(
                            final_ori,
                            os.path.join(save_dir, 'ori', '%d.%s' % (cnt, output_ext)),
                            normalize=False,
                        )
                        atomic_save_image(
                            (recon_image[i]+1) / 2,
                            os.path.join(save_dir, 'recon', '%d.%s' % (cnt, output_ext)),
                            normalize=False,
                        )
                        atomic_save_image(
                            final_mask,
                            os.path.join(save_dir, 'mask', '%d.%s' % (cnt, output_ext)),
                        )
                        atomic_save_image(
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
                            'global_one_to_one': bool(batch.get('global_one_to_one', torch.tensor([False]))[i]),
                            'max_mask_area_ratio': opt.max_mask_area_ratio,
                            'max_mask_bbox_side': opt.max_mask_bbox_side,
                            'native_crop_size': opt.native_crop_size or 256,
                            'selected_crop_size': int(
                                batch.get('selected_crop_size', torch.tensor([opt.native_crop_size or 256]))[i]
                            ),
                            'adaptive_crop_sizes': opt.adaptive_crop_sizes or [],
                            'adaptive_crop_bbox_thresholds': opt.adaptive_crop_bbox_thresholds or [],
                            'mask_area_pixels': int(batch.get('mask_area_pixels', torch.tensor([-1]))[i]),
                            'mask_area_ratio': float(batch.get('mask_area_ratio', torch.tensor([float('nan')]))[i]),
                            'mask_bbox_size_wh': batch.get('mask_bbox_size', torch.zeros((1, 2), dtype=torch.int64))[i].tolist(),
                            'candidate_rank': int(batch.get('candidate_rank', torch.tensor([-1]))[i]),
                            'shuffle_defects': opt.shuffle_defects,
                            'mask_root': opt.mask_root,
                            'placement_search': bool(batch.get('placement_search', torch.tensor([False]))[i]),
                            'placement_search_requested': bool(batch.get('placement_search_requested', torch.tensor([False]))[i]),
                            'placement_score': float(batch.get('placement_score', torch.tensor([float('nan')]))[i]),
                            'placement_stride': opt.placement_stride,
                            'lab_color_match': opt.lab_color_match,
                            'ddim_steps': opt.ddim_steps,
                            'ddim_eta': opt.ddim_eta,
                            'composition': 'binary_mask',
                        }
                        metadata_path = os.path.join(save_dir, 'metadata', '%d.json' % cnt)
                        metadata_temporary = os.path.join(
                            save_dir, 'metadata', f'.{cnt}.tmp-{os.getpid()}.json'
                        )
                        with open(metadata_temporary, 'w', encoding='utf-8') as f:
                            json.dump(metadata, f, ensure_ascii=False, indent=2)
                        os.replace(metadata_temporary, metadata_path)
                        cnt+=1
                        overall_progress.update(1)
                        if cnt >= opt.num_samples:
                            break
            if cnt >= opt.num_samples:
                break
    overall_progress.close()

#python generate_with_mask.py --sample_name=screw --anomaly_name=thread_side --adaptive_mask
#python generate_with_mask.py --sample_name=wood --anomaly_name=color --adaptive_mask

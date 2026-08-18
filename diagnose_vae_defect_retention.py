import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from ldm.util import instantiate_from_config


def crop_box_from_mask(mask, size):
    ys, xs = np.where(mask >= 128)
    if not len(xs):
        return None
    cx = int(round((int(xs.min()) + int(xs.max())) / 2))
    cy = int(round((int(ys.min()) + int(ys.max())) / 2))
    height, width = mask.shape
    left = min(max(cx - size // 2, 0), width - size)
    top = min(max(cy - size // 2, 0), height - size)
    return left, top, left + size, top + size


class DefectPatchDataset(Dataset):
    def __init__(self, image_dir, mask_dir, size):
        masks = sorted(Path(mask_dir).glob("*_mask.png"))
        self.items = []
        for mask_path in masks:
            image_path = Path(image_dir) / (mask_path.stem.removesuffix("_mask") + ".png")
            if image_path.exists():
                self.items.append((image_path, mask_path))
        self.size = size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image_path, mask_path = self.items[index]
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        box = crop_box_from_mask(mask, self.size)
        if box is None:
            raise ValueError(f"empty mask: {mask_path}")
        left, top, right, bottom = box
        image = image[top:bottom, left:right]
        mask = mask[top:bottom, left:right]
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        return tensor, torch.from_numpy((mask >= 128).astype(np.uint8)), index, str(image_path), str(mask_path)


def load_vae(config_paths, checkpoint, device):
    config = OmegaConf.merge(*[OmegaConf.load(path) for path in config_paths])
    vae = instantiate_from_config(config.model.params.first_stage_config)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = payload["state_dict"]
    prefix = "first_stage_model."
    vae_state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    missing, unexpected = vae.load_state_dict(vae_state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"VAE checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return vae.eval().to(device)


def ring_from_mask(mask, pixels=12):
    kernel = np.ones((pixels * 2 + 1, pixels * 2 + 1), np.uint8)
    return (cv2.dilate(mask.astype(np.uint8), kernel) > 0) & ~mask


def metrics_for(original, recon, mask):
    original_f = original.astype(np.float32)
    recon_f = recon.astype(np.float32)
    error = np.abs(original_f - recon_f).mean(axis=2)
    ring = ring_from_mask(mask)
    if not ring.any():
        ring = ~mask
    in_mean = original_f[mask].mean(axis=0)
    ring_mean = original_f[ring].mean(axis=0)
    recon_in_mean = recon_f[mask].mean(axis=0)
    recon_ring_mean = recon_f[ring].mean(axis=0)
    input_contrast = float(np.linalg.norm(in_mean - ring_mean))
    recon_contrast = float(np.linalg.norm(recon_in_mean - recon_ring_mean))
    gray_in = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    gray_rec = cv2.cvtColor(recon, cv2.COLOR_RGB2GRAY)
    edge_in = np.abs(cv2.Laplacian(gray_in, cv2.CV_32F))[mask].mean()
    edge_rec = np.abs(cv2.Laplacian(gray_rec, cv2.CV_32F))[mask].mean()
    return {
        "mask_area_px": int(mask.sum()),
        "mask_area_ratio": float(mask.mean()),
        "mae_mask": float(error[mask].mean()),
        "mae_ring": float(error[ring].mean()),
        "input_contrast": input_contrast,
        "recon_contrast": recon_contrast,
        "contrast_retention": recon_contrast / max(input_contrast, 1e-6),
        "edge_retention": float(edge_rec / max(float(edge_in), 1e-6)),
    }


def save_visual(root, index, original, recon, mask):
    stem = f"{index:05d}.png"
    Image.fromarray(original).save(root / "original" / stem)
    Image.fromarray(recon).save(root / "reconstruction" / stem)
    overlay = original.astype(np.float32)
    overlay[mask] = overlay[mask] * 0.55 + np.array([255, 32, 32], np.float32) * 0.45
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = np.ascontiguousarray(np.clip(overlay, 0, 255).astype(np.uint8))
    cv2.drawContours(overlay, contours, -1, (255, 255, 0), 2)
    Image.fromarray(overlay).save(root / "mask_overlay" / stem)
    difference = np.abs(original.astype(np.int16) - recon.astype(np.int16)).astype(np.uint8)
    Image.fromarray(np.clip(difference * 4, 0, 255).astype(np.uint8)).save(root / "difference_x4" / stem)


def make_sheet(root, indices, output, thumb=192, cols=4):
    rows = int(np.ceil(len(indices) / cols))
    sheet = Image.new("RGB", (cols * thumb * 2, rows * (thumb + 20)), "white")
    draw = ImageDraw.Draw(sheet)
    for position, index in enumerate(indices):
        name = f"{index:05d}.png"
        original = Image.open(root / "original" / name).convert("RGB").resize((thumb, thumb))
        recon = Image.open(root / "reconstruction" / name).convert("RGB").resize((thumb, thumb))
        x = (position % cols) * thumb * 2
        y = (position // cols) * (thumb + 20)
        sheet.paste(original, (x, y))
        sheet.paste(recon, (x + thumb, y))
        draw.text((x + 4, y + thumb + 2), f"{index}: original | VAE", fill="black")
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/mvtec_v2")
    parser.add_argument("--sample_name", default="pcb")
    parser.add_argument("--anomaly_name", default="GE2-C")
    parser.add_argument("--checkpoint", default="models/ldm/text2img-large/model.ckpt")
    parser.add_argument("--base", nargs="+", default=[
        "configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml",
        "configs/latent-diffusion/anomalydiffusion-4090-native.yaml",
    ])
    parser.add_argument("--output_root", default="vae_diagnostics_mvtecv2")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--visual_samples", type=int, default=64)
    args = parser.parse_args()

    torch.manual_seed(23)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_dir = Path(args.data_root) / args.sample_name / "test" / args.anomaly_name
    mask_dir = Path(args.data_root) / args.sample_name / "ground_truth" / args.anomaly_name
    dataset = DefectPatchDataset(image_dir, mask_dir, args.patch_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    vae = load_vae(args.base, args.checkpoint, device)
    root = Path(args.output_root) / args.sample_name / args.anomaly_name
    for name in ["original", "reconstruction", "mask_overlay", "difference_x4"]:
        (root / name).mkdir(parents=True, exist_ok=True)

    rows = []
    visuals = set(np.linspace(0, len(dataset) - 1, min(args.visual_samples, len(dataset)), dtype=int).tolist())
    with torch.inference_mode():
        for tensors, masks, indices, image_paths, mask_paths in loader:
            reconstructed, _ = vae(tensors.to(device), sample_posterior=False)
            originals = ((tensors + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
            recons = ((reconstructed.cpu() + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
            for original, recon, mask_tensor, index, image_path, mask_path in zip(
                originals, recons, masks, indices.tolist(), image_paths, mask_paths
            ):
                mask = mask_tensor.numpy().astype(bool)
                row = {"index": index, "image_path": image_path, "mask_path": mask_path}
                row.update(metrics_for(original, recon, mask))
                rows.append(row)
                if index in visuals:
                    save_visual(root, index, original, recon, mask)

    fields = list(rows[0].keys())
    with open(root / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    numeric = [key for key in fields if key not in {"index", "image_path", "mask_path"}]
    summary = {"samples": len(rows), "latent_shape": [4, 32, 32], "posterior": "mode"}
    for key in numeric:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary[key] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p10": float(np.percentile(values, 10)),
            "p90": float(np.percentile(values, 90)),
        }
    with open(root / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    make_sheet(root, sorted(visuals), root / "contact_sheet_original_vs_vae.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

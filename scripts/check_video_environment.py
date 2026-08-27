import importlib
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import torch


REQUIRED_MODULES = [
    "albumentations",
    "cv2",
    "einops",
    "imageio",
    "imgaug",
    "kornia",
    "lpips",
    "omegaconf",
    "open_clip",
    "pytorch_lightning",
    "taming.modules.vqvae.quantize",
    "tensorboard",
    "timm",
    "torchmetrics",
    "transformers",
    "webdataset",
]


def main():
    print("Python environment:", os.sys.executable)
    for module_name in REQUIRED_MODULES:
        importlib.import_module(module_name)
        print("[OK]", module_name)

    assert torch.cuda.is_available(), "CUDA is not available"
    assert (12, 0) in [torch.cuda.get_device_capability(0)], "Expected an sm_120 GPU"
    probe = torch.randn(256, 256, device="cuda")
    _ = probe @ probe
    print("[OK] CUDA:", torch.cuda.get_device_name(0), torch.version.cuda)

    checkpoint = Path("models/ldm/text2img-large/model.ckpt")
    assert checkpoint.is_file(), f"Missing checkpoint: {checkpoint}"
    assert checkpoint.stat().st_size == 6152314307, "Checkpoint download is incomplete"
    print("[OK] checkpoint:", checkpoint, checkpoint.stat().st_size)


if __name__ == "__main__":
    main()

import numpy as np
import torch

from ldm.data.personalized import adaptive_native_crop_size
from ldm.models.diffusion.ddpm import mask_to_latent


def test_mask_to_latent_preserves_small_component_beside_large_component():
    mask = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
    mask[:, :, 32:96, 32:96] = 1
    mask[:, :, 203:205, 203:205] = 1
    latent = mask_to_latent(mask, (32, 32))
    assert latent[0, 0, 8, 8] == 1
    assert latent[0, 0, 25:27, 25:27].any()


def test_adaptive_native_crop_size_uses_mask_bbox_side():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[20:32, 40:50] = 255
    assert adaptive_native_crop_size(mask, (64, 128, 256), (16, 48)) == 64
    mask[20:60, 40:70] = 255
    assert adaptive_native_crop_size(mask, (64, 128, 256), (16, 48)) == 128
    mask[20:90, 40:70] = 255
    assert adaptive_native_crop_size(mask, (64, 128, 256), (16, 48)) == 256


def test_adaptive_native_crop_size_rejects_invalid_threshold_count():
    mask = np.zeros((32, 32), dtype=np.uint8)
    try:
        adaptive_native_crop_size(mask, (64, 128, 256), (16,))
    except ValueError as error:
        assert "one fewer" in str(error)
    else:
        raise AssertionError("invalid adaptive crop configuration was accepted")

"""LoRA adapters for every attention projection in the latent-diffusion U-Net.

The adapters are intentionally independent of external PEFT packages so that
old AnomalyDiffusion environments can train and load them reproducibly.
"""

from collections import OrderedDict

import torch
import torch.nn as nn

from ldm.modules.attention import BasicTransformerBlock


class LoRALinear(nn.Module):
    """Frozen linear projection plus a trainable low-rank residual."""

    def __init__(self, base_layer, rank=8, alpha=16.0, dropout=0.1):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base_layer)!r}")
        if rank < 1:
            raise ValueError("LoRA rank must be at least 1")
        if dropout < 0 or dropout >= 1:
            raise ValueError("LoRA dropout must be in [0, 1)")

        self.base_layer = base_layer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_dropout = nn.Dropout(float(dropout)) if dropout else nn.Identity()
        self.lora_down = nn.Linear(base_layer.in_features, self.rank, bias=False)
        self.lora_up = nn.Linear(self.rank, base_layer.out_features, bias=False)

        self.base_layer.requires_grad_(False)
        nn.init.normal_(self.lora_down.weight, std=1.0 / self.rank)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x):
        base_output = self.base_layer(x)
        # Keep adapters in fp32 even when the frozen base model uses low-VRAM
        # fp16.  Convert only the small low-rank path, then restore output dtype.
        adapter_input = x.to(dtype=self.lora_down.weight.dtype)
        adapter_output = self.lora_up(self.lora_down(self.lora_dropout(adapter_input)))
        return base_output + adapter_output.to(dtype=base_output.dtype) * self.scaling


def _wrap_projection(attention, projection_name, rank, alpha, dropout):
    if projection_name == "to_out":
        original = attention.to_out[0]
        if not isinstance(original, LoRALinear):
            attention.to_out[0] = LoRALinear(original, rank, alpha, dropout)
        return
    original = getattr(attention, projection_name)
    if not isinstance(original, LoRALinear):
        setattr(attention, projection_name, LoRALinear(original, rank, alpha, dropout))


def inject_unet_attention_lora(unet, rank=8, alpha=16.0, dropout=0.1):
    """Inject LoRA into attn1 and attn2 q/k/v/out in all U-Net stages."""
    block_count = 0
    projection_count = 0
    for module in unet.modules():
        if not isinstance(module, BasicTransformerBlock):
            continue
        block_count += 1
        for attention_name in ("attn1", "attn2"):
            attention = getattr(module, attention_name)
            for projection_name in ("to_q", "to_k", "to_v", "to_out"):
                _wrap_projection(attention, projection_name, rank, alpha, dropout)
                projection_count += 1
    if not block_count:
        raise RuntimeError("No BasicTransformerBlock was found in the U-Net")
    return {"transformer_blocks": block_count, "projections": projection_count}


def iter_lora_parameters(module):
    for child in module.modules():
        if isinstance(child, LoRALinear):
            yield from child.lora_down.parameters()
            yield from child.lora_up.parameters()


def lora_state_dict(module):
    state = OrderedDict()
    for name, value in module.state_dict().items():
        if ".lora_down." in name or ".lora_up." in name:
            state[name] = value.detach().cpu()
    return state


def save_unet_attention_lora(module, path, rank, alpha, dropout):
    state = lora_state_dict(module)
    if not state:
        raise RuntimeError("Cannot save U-Net Attention LoRA: no adapter tensors found")
    torch.save(
        {
            "format": "anomalydiffusion_unet_attention_lora_v1",
            "rank": int(rank),
            "alpha": float(alpha),
            "dropout": float(dropout),
            "state_dict": state,
        },
        path,
    )


def load_unet_attention_lora(module, path, map_location="cpu"):
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"Invalid U-Net Attention LoRA checkpoint: {path}")
    incompatible = module.load_state_dict(checkpoint["state_dict"], strict=False)
    unexpected = list(incompatible.unexpected_keys)
    if unexpected:
        raise RuntimeError(f"Unexpected U-Net Attention LoRA keys: {unexpected[:8]}")
    expected = set(checkpoint["state_dict"])
    loaded = expected.difference(incompatible.missing_keys)
    if loaded != expected:
        missing = sorted(expected.difference(loaded))
        raise RuntimeError(f"U-Net Attention LoRA keys were not loaded: {missing[:8]}")
    return checkpoint

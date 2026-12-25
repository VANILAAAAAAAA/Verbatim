"""Wan 2.1 VACE 1.3B with LoRA on self-attention and feed-forward layers."""

import functools
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
LORA_LAYERS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "ffn.net.0.proj",
    "ffn.net.2",
)


def rotary(x, cos, sin):
    left, right = x.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = cos[..., 0::2], sin[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = left * c - right * s
    out[..., 1::2] = left * s + right * c
    return out


class ViewAttention:
    """Self-attention that records its queries and keys in the layers net.layers."""

    def __init__(self, net, layer):
        self.net = net
        self.layer = layer

    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None
    ):
        heads = attn.heads
        q = attn.norm_q(attn.to_q(hidden_states)).unflatten(2, (heads, -1))
        k = attn.norm_k(attn.to_k(hidden_states)).unflatten(2, (heads, -1))
        v = attn.to_v(hidden_states).unflatten(2, (heads, -1))
        if rotary_emb is not None:
            q = rotary(q, *rotary_emb)
            k = rotary(k, *rotary_emb)
        if self.layer in self.net.layers:
            self.net.record.setdefault(self.layer, (q, k))
        x = F.scaled_dot_product_attention(*(a.transpose(1, 2) for a in (q, k, v)))
        x = x.transpose(1, 2).flatten(2, 3).type_as(hidden_states)
        return attn.to_out[1](attn.to_out[0](x))


class Codec:
    """Wan VAE that encodes every view on its own, with normalized latents."""

    def __init__(self, base):
        from diffusers import AutoencoderKLWan

        vae = AutoencoderKLWan.from_pretrained(base, subfolder="vae", torch_dtype=torch.float32)
        self.vae = vae.cuda().eval().requires_grad_(False)
        self.mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, -1, 1, 1, 1)
        self.std = torch.tensor(vae.config.latents_std, device="cuda").view(1, -1, 1, 1, 1)

    @torch.no_grad()
    def encode(self, images):
        frames = []
        for image in images:
            z = self.vae.encode(image[None, :, None].float()).latent_dist.mode()
            frames.append(((z - self.mean) / self.std)[:, :, 0])
        return torch.cat(frames)

    def decode(self, z):
        self.vae.clear_cache()
        try:
            return self.vae.decode(z[:, :, None] * self.std + self.mean).sample[:, :, 0]
        finally:
            self.vae.clear_cache()


class Network:
    def __init__(self, base, checkpoint, train=False):
        from diffusers import WanVACETransformer3DModel
        from peft import LoraConfig

        self.layers = set()
        self.record = {}
        tr = WanVACETransformer3DModel.from_pretrained(
            str(base), subfolder="transformer", torch_dtype=torch.bfloat16
        )
        for i, block in enumerate(tr.blocks):
            block.attn1.set_processor(ViewAttention(self, i))
        targets = [
            f"{group}.{i}.{layer}"
            for group in ("blocks", "vace_blocks")
            for i in range(len(getattr(tr, group)))
            for layer in LORA_LAYERS
        ]
        tr.add_adapter(LoraConfig(r=16, lora_alpha=16, target_modules=targets))
        tr.requires_grad_(False).cuda().eval()
        self.transformer = tr
        self.params = {name: p for name, p in tr.named_parameters() if "lora_" in name}
        state = load_file(checkpoint)
        if state.keys() != self.params.keys():
            raise ValueError(f"{checkpoint} does not hold the LoRA weights of this model")
        with torch.no_grad():
            for name, p in self.params.items():
                p.copy_(state[name])
        if train:
            import torch.utils.checkpoint as ck

            tr.train()
            for p in self.params.values():
                p.data = p.data.float()
                p.requires_grad_(True)
            tr.enable_gradient_checkpointing(functools.partial(ck.checkpoint, use_reentrant=False))
        text = load_file(WEIGHTS / "empty_prompt.safetensors")["text"]
        self.text = text.to(torch.bfloat16).cuda()
        self.codec = Codec(str(base))

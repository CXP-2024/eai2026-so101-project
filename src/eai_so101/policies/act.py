"""Spatial-token Action Chunking with Transformers (ACT) for single-arm and dual-arm SO-101."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_2d_sincos_pos_embed(height: int, width: int, dim: int, device: torch.device) -> torch.Tensor:
    """Return `(1, height*width, dim)` 2D sinusoidal positional embedding."""
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.arange(quarter, dtype=torch.float32, device=device) / quarter
    omega = 1.0 / (10000.0 ** omega)

    grid_y = torch.arange(height, dtype=torch.float32, device=device)
    grid_x = torch.arange(width, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return pos.unsqueeze(0)  # (1, H*W, dim)


def _sinusoid_1d(length: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


@dataclass
class ACTConfig:
    state_dim: int = 6
    action_dim: int = 6
    num_cams: int = 2
    chunk_size: int = 24
    img_h: int = 240
    img_w: int = 320
    d_model: int = 256
    nhead: int = 8
    dim_feedforward: int = 1024
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    latent_dim: int = 32
    dropout: float = 0.1
    kl_weight: float = 5.0
    gripper_loss_weight: float = 2.0
    pretrained_backbone: bool = True
    backbone: str = "resnet18"  # "resnet18" | "dinov2_vits14"
    freeze_vision_blocks: int = 0


class ResNetSpatialEncoder(nn.Module):
    """ResNet-18 spatial feature extractor retaining the full H/32 x W/32 feature grid."""

    def __init__(self, d_model: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            backbone = resnet18(weights=weights)
        except Exception:
            backbone = resnet18(weights=None)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.proj = nn.Conv2d(512, d_model, kernel_size=1)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `(B, 3, H, W)` in [0, 1] -> `(B, d_model, Hf, Wf)`."""
        x_norm = (x - self.mean) / self.std
        feat = self.stem(x_norm)
        return self.proj(feat)




class _DINOv2PatchEmbed(nn.Module):
    def __init__(self, embed_dim: int = 384, patch_size: int = 14) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _DINOv2Attention(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class _DINOv2LayerScale(nn.Module):
    def __init__(self, dim: int = 384, init_values: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _DINOv2MLP(nn.Module):
    def __init__(self, dim: int = 384, hidden_dim: int = 1536) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _DINOv2Block(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DINOv2Attention(dim, num_heads)
        self.ls1 = _DINOv2LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DINOv2MLP(dim, dim * 4)
        self.ls2 = _DINOv2LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class _DINOv2ViTS14Core(nn.Module):
    """Pure-PyTorch zero-dependency DINOv2 ViT-S/14 matching `dinov2_vits14_pretrain.pth`."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_size = 14
        self.embed_dim = 384
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, 384))
        self.mask_token = nn.Parameter(torch.zeros(1, 384))
        self.patch_embed = _DINOv2PatchEmbed(384, 14)
        self.blocks = nn.ModuleList([_DINOv2Block(384, 6) for _ in range(12)])
        self.norm = nn.LayerNorm(384, eps=1e-6)

    def _interp_pos_embed(self, h_patches: int, w_patches: int, dtype: torch.dtype) -> torch.Tensor:
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2).float()
        if h_patches != 37 or w_patches != 37:
            patch_pos = F.interpolate(
                patch_pos,
                size=(h_patches, w_patches),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, h_patches * w_patches, 384).to(dtype)
        return torch.cat([cls_pos.to(dtype), patch_pos], dim=1)

    def forward_spatial(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        hp, wp = H // 14, W // 14
        if H != hp * 14 or W != wp * 14:
            x = F.interpolate(x, size=(hp * 14, wp * 14), mode="bilinear", align_corners=False)
        tokens = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self._interp_pos_embed(hp, wp, tokens.dtype)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        patch_tokens = tokens[:, 1:]  # (B, hp*wp, 384)
        return patch_tokens.transpose(1, 2).reshape(B, 384, hp, wp)


class DINOv2SpatialEncoder(nn.Module):
    """Domain-robust DINOv2 ViT-S/14 spatial encoder with pure-PyTorch offline inference."""

    DEFAULT_CACHE_PATHS = (
        "/root/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth",
    )

    def __init__(self, d_model: int = 256, pretrained: bool = True, freeze_blocks: int = 12) -> None:
        super().__init__()
        self.stem = _DINOv2ViTS14Core()
        self.freeze_blocks = int(freeze_blocks)
        if pretrained:
            loaded = False
            for cand in self.DEFAULT_CACHE_PATHS:
                from pathlib import Path as _P
                if _P(cand).is_file():
                    sd = torch.load(cand, map_location="cpu", weights_only=True)
                    self.stem.load_state_dict(sd, strict=True)
                    loaded = True
                    break
            if not loaded:
                sd = torch.hub.load_state_dict_from_url(
                    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
                    map_location="cpu",
                )
                self.stem.load_state_dict(sd, strict=True)

        # Freeze requested depth (12 = 100% frozen geometry encoder)
        if self.freeze_blocks >= 12:
            for p in self.stem.parameters():
                p.requires_grad_(False)
        elif self.freeze_blocks > 0:
            for p in (self.stem.cls_token, self.stem.pos_embed, self.stem.mask_token):
                p.requires_grad_(False)
            for p in self.stem.patch_embed.parameters():
                p.requires_grad_(False)
            for blk in self.stem.blocks[: self.freeze_blocks]:
                for p in blk.parameters():
                    p.requires_grad_(False)

        self.proj = nn.Sequential(
            nn.Conv2d(384, d_model, kernel_size=1),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.mean) / self.std
        if self.freeze_blocks >= 12:
            with torch.no_grad():
                feat = self.stem.forward_spatial(x_norm)
        else:
            feat = self.stem.forward_spatial(x_norm)
        return self.proj(feat)


class ACTPolicy(nn.Module):
    """Action Chunking with Transformers using multi-view spatial tokens + CVAE style latent."""

    def __init__(self, cfg: ACTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.backbone == "dinov2_vits14":
            self.vision_encoder = DINOv2SpatialEncoder(
                d_model=cfg.d_model,
                pretrained=cfg.pretrained_backbone,
                freeze_blocks=cfg.freeze_vision_blocks,
            )
        else:
            self.vision_encoder = ResNetSpatialEncoder(
                d_model=cfg.d_model,
                pretrained=cfg.pretrained_backbone,
            )
        self.cam_embed = nn.Embedding(cfg.num_cams, cfg.d_model)
        self.proprio_proj = nn.Linear(cfg.state_dim, cfg.d_model)
        self.proprio_pos = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.latent_pos = nn.Parameter(torch.zeros(1, 1, cfg.d_model))

        # CVAE style encoder (training only)
        self.cls_embed = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.cvae_state_proj = nn.Linear(cfg.state_dim, cfg.d_model)
        self.cvae_action_proj = nn.Linear(cfg.action_dim, cfg.d_model)
        cvae_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cvae_encoder = nn.TransformerEncoder(cvae_layer, num_layers=3)
        self.latent_head = nn.Linear(cfg.d_model, cfg.latent_dim * 2)
        self.latent_proj = nn.Linear(cfg.latent_dim, cfg.d_model)

        # Main encoder & decoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_encoder_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.num_decoder_layers)
        self.query_embed = nn.Parameter(torch.randn(1, cfg.chunk_size, cfg.d_model) * 0.02)
        self.action_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.action_dim),
        )

    def _encode_latent(
        self,
        state: torch.Tensor,
        actions: torch.Tensor | None,
        is_pad: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        B = state.shape[0]
        if actions is None:
            z = torch.zeros(B, self.cfg.latent_dim, device=state.device, dtype=state.dtype)
            return z, None, None

        cls_tok = self.cls_embed.expand(B, -1, -1)
        s_tok = self.cvae_state_proj(state).unsqueeze(1)
        a_tok = self.cvae_action_proj(actions)
        seq = torch.cat([cls_tok, s_tok, a_tok], dim=1)
        pe = _sinusoid_1d(seq.shape[1], self.cfg.d_model, state.device)
        seq = seq + pe

        pad_mask = None
        if is_pad is not None:
            prefix = torch.zeros(B, 2, dtype=torch.bool, device=state.device)
            pad_mask = torch.cat([prefix, is_pad > 0.5], dim=1)

        out = self.cvae_encoder(seq, src_key_padding_mask=pad_mask)
        stats = self.latent_head(out[:, 0])
        mu, logvar = stats.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -10.0, 4.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return z, mu, logvar

    def _encode_vision_tokens(self, images: torch.Tensor) -> torch.Tensor:
        """images: `(B, num_cams, 3, H, W)` -> `(B, num_cams * Hf * Wf, d_model)`."""
        B, C, _, H, W = images.shape
        flat = images.reshape(B * C, 3, H, W)
        fmap = self.vision_encoder(flat)  # (B*C, d, Hf, Wf)
        _, D, Hf, Wf = fmap.shape
        fmap = fmap.view(B, C, D, Hf, Wf)
        pos2d = build_2d_sincos_pos_embed(Hf, Wf, D, images.device)  # (1, Hf*Wf, D)

        cam_tokens = []
        for c_idx in range(C):
            tok = fmap[:, c_idx].flatten(2).transpose(1, 2)  # (B, Hf*Wf, D)
            cam_bias = self.cam_embed(torch.tensor(c_idx, device=images.device)).view(1, 1, D)
            tok = tok + pos2d + cam_bias
            cam_tokens.append(tok)
        return torch.cat(cam_tokens, dim=1)

    def forward(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        z, mu, logvar = self._encode_latent(state, actions, is_pad)
        z_tok = self.latent_proj(z).unsqueeze(1) + self.latent_pos
        s_tok = self.proprio_proj(state).unsqueeze(1) + self.proprio_pos
        vis_tok = self._encode_vision_tokens(images)

        src = torch.cat([z_tok, s_tok, vis_tok], dim=1)
        memory = self.encoder(src)

        B = images.shape[0]
        tgt = self.query_embed.expand(B, -1, -1)
        dec = self.decoder(tgt, memory)
        pred_actions = self.action_head(dec)
        return pred_actions, mu, logvar

    def compute_loss(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        is_pad: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred, mu, logvar = self.forward(images, state, actions, is_pad)
        l1 = F.l1_loss(pred, actions, reduction="none")  # (B, K, D)

        # Upweight gripper dims (idx 5, and 11 if 12-DoF) for crisp grasp transitions
        dim_w = torch.ones(self.cfg.action_dim, device=pred.device, dtype=pred.dtype)
        dim_w[5] = self.cfg.gripper_loss_weight
        if self.cfg.action_dim == 12:
            dim_w[11] = self.cfg.gripper_loss_weight
        l1 = l1 * dim_w.view(1, 1, -1)

        # Weight active steps 1.0, padded end-of-episode hold steps 0.35
        step_w = torch.where(is_pad > 0.5, 0.35, 1.0).unsqueeze(-1)
        recon_loss = (l1 * step_w).sum() / (step_w.sum() * self.cfg.action_dim + 1e-8)

        assert mu is not None and logvar is not None
        mu_f = mu.float()
        logvar_f = logvar.float()
        kl = -0.5 * torch.sum(1.0 + logvar_f - mu_f.pow(2) - logvar_f.exp(), dim=-1).mean()
        total = recon_loss.float() + self.cfg.kl_weight * kl
        return total, {
            "loss": float(total.detach()),
            "l1": float(recon_loss.detach()),
            "kl": float(kl.detach()),
        }


class ACTPolicyRunner:
    """Closed-loop inference wrapper supporting temporal ensembling and chunked rollout."""

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        replan_every: int = 8,
        temporal_ensemble: bool = False,
        ensemble_m: float = 0.03,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = ACTConfig(**ckpt["config"])
        self.cfg.pretrained_backbone = False
        self.model = ACTPolicy(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        stats = ckpt["stats"]
        self.state_mean = np.asarray(stats["state_mean"], dtype=np.float32)
        self.state_std = np.asarray(stats["state_std"], dtype=np.float32)
        self.action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
        self.action_std = np.asarray(stats["action_std"], dtype=np.float32)

        self.replan_every = max(1, int(replan_every))
        self.temporal_ensemble = temporal_ensemble
        self.ensemble_m = ensemble_m

        self._step_t = 0
        self._cached_chunk: np.ndarray | None = None
        self._chunk_cursor = 0
        self._history_preds: list[tuple[int, np.ndarray]] = []

    def reset(self, **kwargs: Any) -> None:
        self._step_t = 0
        self._cached_chunk = None
        self._chunk_cursor = 0
        self._history_preds.clear()

    def _preprocess_obs(self, obs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        imgs = obs["images"]
        if self.cfg.num_cams == 2:
            raw_views = [imgs["front"], imgs["wrist"]]
        else:
            lw = imgs.get("left_wrist", np.zeros_like(imgs["front"]))
            rw = imgs.get("right_wrist", imgs.get("wrist", np.zeros_like(imgs["front"])))
            raw_views = [imgs["front"], lw, rw]

        resized = []
        for rgb in raw_views:
            if rgb.shape[0] != self.cfg.img_h or rgb.shape[1] != self.cfg.img_w:
                rgb = cv2.resize(rgb, (self.cfg.img_w, self.cfg.img_h), interpolation=cv2.INTER_AREA)
            resized.append(rgb)
        arr = np.stack(resized, axis=0)
        img_t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().unsqueeze(0).to(self.device) / 255.0

        st = obs["state"]
        if self.cfg.state_dim == 6:
            if "right_arm" in st:
                s_vec = np.asarray(st["right_arm"], dtype=np.float32)
            else:
                s_vec = np.asarray(st["arm"], dtype=np.float32)[:6]
        else:
            if "left_arm" in st and "right_arm" in st:
                s_vec = np.concatenate([st["left_arm"], st["right_arm"]], axis=-1).astype(np.float32)
            else:
                arm = np.asarray(st["arm"], dtype=np.float32)
                s_vec = arm if arm.shape[0] == 12 else np.concatenate([arm, arm], axis=-1)
        s_norm = (s_vec - self.state_mean) / self.state_std
        s_t = torch.from_numpy(s_norm).unsqueeze(0).to(self.device)
        return img_t, s_t

    @torch.inference_mode()
    def predict_chunk(self, obs: dict[str, Any]) -> np.ndarray:
        img_t, s_t = self._preprocess_obs(obs)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            pred_norm, _, _ = self.model(img_t, s_t, actions=None, is_pad=None)
        pred = pred_norm[0].float().cpu().numpy() * self.action_std + self.action_mean
        return pred

    def get_step_action(self, obs: dict[str, Any]) -> np.ndarray:
        """Return single-step action using either temporal ensembling or chunk caching."""
        if self.temporal_ensemble:
            chunk = self.predict_chunk(obs)
            self._history_preds.append((self._step_t, chunk))
            # Prune expired chunks
            cutoff = self._step_t - self.cfg.chunk_size + 1
            self._history_preds = [(t0, c) for (t0, c) in self._history_preds if t0 >= cutoff]

            num = np.zeros(self.cfg.action_dim, dtype=np.float64)
            den = 0.0
            for t0, c in self._history_preds:
                offset = self._step_t - t0
                if 0 <= offset < len(c):
                    w = math.exp(-self.ensemble_m * offset)
                    num += w * c[offset]
                    den += w
            self._step_t += 1
            return (num / max(den, 1e-8)).astype(np.float32)

        if self._cached_chunk is None or self._chunk_cursor >= min(self.replan_every, len(self._cached_chunk)):
            self._cached_chunk = self.predict_chunk(obs)
            self._chunk_cursor = 0
        act = self._cached_chunk[self._chunk_cursor].copy()
        self._chunk_cursor += 1
        self._step_t += 1
        return act.astype(np.float32)

    def get_action(self, obs: dict[str, Any], horizon: int = 16) -> np.ndarray:
        """Return `(horizon, action_dim)` action chunk matching `dummy_eval.py`."""
        chunk = self.predict_chunk(obs)
        if len(chunk) >= horizon:
            return chunk[:horizon].astype(np.float32)
        pad = np.repeat(chunk[-1:], horizon - len(chunk), axis=0)
        return np.concatenate([chunk, pad], axis=0).astype(np.float32)

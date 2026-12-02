"""Language-conditioned multi-task ACT with FiLM visual modulation and frozen text embeddings."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eai_so101.policies.act import ResNetSpatialEncoder, _sinusoid_1d, build_2d_sincos_pos_embed


_COLORS = ("red", "green", "blue", "yellow")


def _parse_prompt_slot_features(text: str) -> np.ndarray:
    """Parse structured 24-d semantic slot features solely from raw instruction text."""
    vec = np.zeros(24, dtype=np.float32)
    txt = text.lower().strip()

    # [0:2] Active arm (upweighted so left vs right gating is strongly separated)
    is_atomic = False
    if txt.startswith("left arm:"):
        vec[0] = 2.0
        is_atomic = True
    elif txt.startswith("right arm:"):
        vec[1] = 2.0
        is_atomic = True

    # [2:5] Atomic skill
    is_pick = "pick" in txt
    is_place_zone = bool(re.search(r"\bplace\b.*\bin\s+the\s+(left|middle|right)\s+zone", txt))
    is_place_on = bool(re.search(r"\bplace\b.*\bon\s+the\s+(red|green|blue|yellow)\s+cube", txt))
    if is_atomic:
        if is_pick:
            vec[2] = 1.5
        elif is_place_zone:
            vec[3] = 1.5
        elif is_place_on:
            vec[4] = 1.5

    # [5:9] Primary object color after pick/place
    m_obj = re.search(r"(?:pick|place)\s+the\s+(red|green|blue|yellow)\b", txt)
    if m_obj:
        vec[5 + _COLORS.index(m_obj.group(1))] = 1.2

    # [9:12] Target zone
    m_zone = re.search(r"in\s+the\s+(left|middle|right)\s+zone", txt)
    if m_zone and is_atomic:
        vec[9 + ("left", "middle", "right").index(m_zone.group(1))] = 1.2

    # [12:16] Base object color for place_on
    m_base = re.search(r"on\s+the\s+(red|green|blue|yellow)\s+cube", txt)
    if m_base:
        vec[12 + _COLORS.index(m_base.group(1))] = 1.2

    # [16:19] Placement slot
    if is_place_zone:
        if "(front)" in txt:
            vec[16] = 1.6
        elif "(back)" in txt:
            vec[17] = 1.6
        else:
            vec[18] = 1.6

    # [19] Atomic vs flat episode flag
    vec[19] = 1.0 if is_atomic else 0.0

    # [20:24] Flat episode color -> zone polarity (+1 left, -1 right)
    if not is_atomic:
        for clause in re.split(r"[,;.]|\band\s+the\b|\bthen\b", txt):
            polarity = 0.0
            if "left zone" in clause:
                polarity = 1.0
            elif "right zone" in clause:
                polarity = -1.0
            if polarity != 0.0:
                for c_idx, col in enumerate(_COLORS):
                    if re.search(rf"\b{col}\b", clause):
                        vec[20 + c_idx] = polarity

    return vec


class TextEncoderCache:
    """Hybrid semantic-slot + frozen pretrained text encoder with deterministic fallback & RAM cache."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str = "cuda") -> None:
        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._cache: dict[str, torch.Tensor] = {}
        self.tokenizer = None
        self.encoder = None
        self.base_dim = 384
        self.slot_dim = 24
        self.embed_dim = self.base_dim + self.slot_dim
        self._init_model()

    def _init_model(self) -> None:
        try:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.encoder = AutoModel.from_pretrained(self.model_name).to(self.device)
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.base_dim = int(self.encoder.config.hidden_size)
        except Exception as e:
            print(f"[TextEncoderCache] Warning: could not load {self.model_name} ({e}); using hashed BoW fallback.")
            self.tokenizer = None
            self.encoder = None
            self.base_dim = 384
        self.embed_dim = self.base_dim + self.slot_dim

    def _fallback_embed(self, text: str) -> torch.Tensor:
        vec = np.zeros(self.base_dim, dtype=np.float32)
        tokens = text.lower().replace(":", " ").replace("(", " ").replace(")", " ").split()
        for tok in tokens:
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.base_dim] += 1.0
        for i in range(len(tokens) - 1):
            bg = tokens[i] + "_" + tokens[i + 1]
            h = int(hashlib.sha256(bg.encode("utf-8")).hexdigest(), 16)
            vec[h % self.base_dim] += 1.0
        nrm = float(np.linalg.norm(vec))
        if nrm > 0:
            vec /= nrm
        return torch.from_numpy(vec)

    def _combine_with_slots(self, text: str, bge_vec: torch.Tensor) -> torch.Tensor:
        bge_np = bge_vec.detach().cpu().numpy().astype(np.float32)
        slot_np = _parse_prompt_slot_features(text)
        s_norm = float(np.linalg.norm(slot_np))
        if s_norm > 0.0:
            slot_unit = slot_np / s_norm
            comb = np.concatenate([0.25 * bge_np, 0.97 * slot_unit], axis=0)
        else:
            comb = np.concatenate([bge_np, np.zeros(self.slot_dim, dtype=np.float32)], axis=0)
        c_norm = float(np.linalg.norm(comb))
        if c_norm > 0.0:
            comb /= c_norm
        return torch.from_numpy(comb.astype(np.float32))

    @torch.inference_mode()
    def encode(self, prompts: Sequence[str], target_device: torch.device) -> torch.Tensor:
        missing = [p for p in dict.fromkeys(prompts) if p not in self._cache]
        if missing:
            if self.encoder is not None and self.tokenizer is not None:
                toks = self.tokenizer(missing, padding=True, truncation=True, max_length=64, return_tensors="pt").to(
                    self.device
                )
                out = self.encoder(**toks)
                # Mean pooling over non-pad tokens
                mask = toks["attention_mask"].unsqueeze(-1).float()
                emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                emb = F.normalize(emb, dim=-1).float().cpu()
                for p, e in zip(missing, emb):
                    self._cache[p] = self._combine_with_slots(p, e)
            else:
                for p in missing:
                    self._cache[p] = self._combine_with_slots(p, self._fallback_embed(p))
        stacked = torch.stack([self._cache[p] for p in prompts], dim=0)
        return stacked.to(target_device)


@dataclass
class LangACTConfig:
    state_dim: int = 12
    action_dim: int = 12
    num_cams: int = 3
    chunk_size: int = 24
    img_h: int = 240
    img_w: int = 320
    d_model: int = 256
    nhead: int = 8
    dim_feedforward: int = 1024
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    latent_dim: int = 32
    text_dim: int = 408
    text_model_name: str = "BAAI/bge-small-en-v1.5"
    dropout: float = 0.1
    kl_weight: float = 5.0
    gripper_loss_weight: float = 2.5
    pretrained_backbone: bool = True
    visual_prompt: bool = False


class LangACTPolicy(nn.Module):
    """Language-conditioned dual-arm ACT with FiLM modulation on spatial vision maps + prompt token."""

    def __init__(self, cfg: LangACTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vision_encoder = ResNetSpatialEncoder(d_model=cfg.d_model, pretrained=cfg.pretrained_backbone)
        self.cam_embed = nn.Embedding(cfg.num_cams, cfg.d_model)

        # Text conditioning: FiLM scale+shift on spatial features AND encoder language token
        self.text_mlp = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.film_gen = nn.Linear(cfg.d_model, cfg.d_model * 2)
        self.lang_pos = nn.Parameter(torch.zeros(1, 1, cfg.d_model))

        self.proprio_proj = nn.Linear(cfg.state_dim, cfg.d_model)
        self.proprio_pos = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.latent_pos = nn.Parameter(torch.zeros(1, 1, cfg.d_model))

        # CVAE encoder (conditioned on state, language, action chunk)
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

        # Main transformer encoder & decoder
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
        lang_feat: torch.Tensor,
        actions: torch.Tensor | None,
        is_pad: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        B = state.shape[0]
        if actions is None:
            return torch.zeros(B, self.cfg.latent_dim, device=state.device, dtype=state.dtype), None, None

        cls_tok = self.cls_embed.expand(B, -1, -1)
        s_tok = self.cvae_state_proj(state).unsqueeze(1)
        l_tok = lang_feat.unsqueeze(1)
        a_tok = self.cvae_action_proj(actions)
        seq = torch.cat([cls_tok, s_tok, l_tok, a_tok], dim=1)
        seq = seq + _sinusoid_1d(seq.shape[1], self.cfg.d_model, state.device)

        pad_mask = None
        if is_pad is not None:
            prefix = torch.zeros(B, 3, dtype=torch.bool, device=state.device)
            pad_mask = torch.cat([prefix, is_pad > 0.5], dim=1)

        out = self.cvae_encoder(seq, src_key_padding_mask=pad_mask)
        mu, logvar = self.latent_head(out[:, 0]).chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -10.0, 4.0)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        return z, mu, logvar

    def forward(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        text_emb: torch.Tensor,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        lang_feat = self.text_mlp(text_emb)  # (B, d_model)
        gamma_raw, beta = self.film_gen(lang_feat).chunk(2, dim=-1)
        gamma = 1.0 + gamma_raw  # residual FiLM around identity

        B, C, _, H, W = images.shape
        fmap = self.vision_encoder(images.reshape(B * C, 3, H, W))  # (B*C, d, Hf, Wf)
        _, D, Hf, Wf = fmap.shape
        fmap = fmap.view(B, C, D, Hf, Wf)

        # Apply FiLM modulation across spatial tokens
        fmap = fmap * gamma.view(B, 1, D, 1, 1) + beta.view(B, 1, D, 1, 1)
        pos2d = build_2d_sincos_pos_embed(Hf, Wf, D, images.device)

        cam_tokens = []
        for c_idx in range(C):
            tok = fmap[:, c_idx].flatten(2).transpose(1, 2)
            cam_bias = self.cam_embed(torch.tensor(c_idx, device=images.device)).view(1, 1, D)
            cam_tokens.append(tok + pos2d + cam_bias)
        vis_tok = torch.cat(cam_tokens, dim=1)

        z, mu, logvar = self._encode_latent(state, lang_feat, actions, is_pad)
        z_tok = self.latent_proj(z).unsqueeze(1) + self.latent_pos
        s_tok = self.proprio_proj(state).unsqueeze(1) + self.proprio_pos
        l_tok = lang_feat.unsqueeze(1) + self.lang_pos

        src = torch.cat([z_tok, l_tok, s_tok, vis_tok], dim=1)
        memory = self.encoder(src)

        tgt = self.query_embed.expand(B, -1, -1)
        dec = self.decoder(tgt, memory)
        return self.action_head(dec), mu, logvar

    def compute_loss(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        text_emb: torch.Tensor,
        actions: torch.Tensor,
        is_pad: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred, mu, logvar = self.forward(images, state, text_emb, actions, is_pad)
        l1 = F.l1_loss(pred, actions, reduction="none")
        dim_w = torch.ones(self.cfg.action_dim, device=pred.device, dtype=pred.dtype)
        dim_w[5] = self.cfg.gripper_loss_weight
        if self.cfg.action_dim == 12:
            dim_w[11] = self.cfg.gripper_loss_weight
        l1 = l1 * dim_w.view(1, 1, -1)

        step_w = torch.where(is_pad > 0.5, 0.35, 1.0).unsqueeze(-1)
        recon = (l1 * step_w).sum() / (step_w.sum() * self.cfg.action_dim + 1e-8)

        assert mu is not None and logvar is not None
        mu_f = mu.float()
        logvar_f = logvar.float()
        kl = -0.5 * torch.sum(1.0 + logvar_f - mu_f.pow(2) - logvar_f.exp(), dim=-1).mean()
        total = recon.float() + self.cfg.kl_weight * kl
        return total, {"loss": float(total.detach()), "l1": float(recon.detach()), "kl": float(kl.detach())}


class LangACTPolicyRunner:
    """Closed-loop inference wrapper for `LangACTPolicy` with prompt caching."""

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        replan_every: int = 8,
        temporal_ensemble: bool = False,
        ensemble_m: float = 0.03,
        text_encoder: TextEncoderCache | None = None,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = LangACTConfig(**ckpt["config"])
        self.cfg.pretrained_backbone = False
        self.model = LangACTPolicy(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        self.text_encoder = text_encoder or TextEncoderCache(self.cfg.text_model_name, device=str(self.device))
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
        self._last_prompt = ""

    def reset(self, **kwargs: Any) -> None:
        self._step_t = 0
        self._cached_chunk = None
        self._chunk_cursor = 0
        self._history_preds.clear()
        self._last_prompt = ""

    def clear_chunk_cache(self) -> None:
        """Call when switching active atomic subgoal so next step immediately queries new prompt."""
        self._cached_chunk = None
        self._chunk_cursor = 0
        self._history_preds.clear()

    def _preprocess(
        self,
        obs: dict[str, Any],
        prompt_override: str | None = None,
        target_norm: tuple[float, float] | None = None,
    ):
        prompt = prompt_override if prompt_override is not None else str(obs.get("prompt", ""))
        if prompt != self._last_prompt:
            self.clear_chunk_cache()
            self._last_prompt = prompt
            self._cached_target_norm = None

        imgs = obs["images"]
        front = imgs["front"]
        lw = imgs.get("left_wrist", np.zeros_like(front))
        rw = imgs.get("right_wrist", imgs.get("wrist", np.zeros_like(front)))
        raw_views = [front, lw, rw]
        resized = [
            cv2.resize(rgb, (self.cfg.img_w, self.cfg.img_h), interpolation=cv2.INTER_AREA)
            if (rgb.shape[0] != self.cfg.img_h or rgb.shape[1] != self.cfg.img_w)
            else rgb
            for rgb in raw_views
        ]
        if getattr(self.cfg, "visual_prompt", False):
            from eai_so101.policies.visual_prompt import draw_target_reticle, parse_subtask_target_norm
            if target_norm is not None:
                self._cached_target_norm = target_norm
            elif getattr(self, "_cached_target_norm", None) is None:
                self._cached_target_norm = parse_subtask_target_norm(front, prompt)
            resized[0] = draw_target_reticle(resized[0], self._cached_target_norm)

        img_t = torch.from_numpy(np.stack(resized, axis=0)).permute(0, 3, 1, 2).float().unsqueeze(0).to(self.device) / 255.0

        st = obs["state"]
        if "left_arm" in st and "right_arm" in st:
            s_vec = np.concatenate([st["left_arm"], st["right_arm"]], axis=-1).astype(np.float32)
        else:
            arm = np.asarray(st["arm"], dtype=np.float32)
            s_vec = arm if arm.shape[0] == 12 else np.concatenate([arm, arm], axis=-1)
        s_norm = (s_vec - self.state_mean) / self.state_std
        s_t = torch.from_numpy(s_norm).unsqueeze(0).to(self.device)
        text_t = self.text_encoder.encode([prompt], self.device)
        return img_t, s_t, text_t

    @torch.inference_mode()
    def predict_chunk(
        self,
        obs: dict[str, Any],
        prompt_override: str | None = None,
        target_norm: tuple[float, float] | None = None,
    ) -> np.ndarray:
        img_t, s_t, text_t = self._preprocess(obs, prompt_override=prompt_override, target_norm=target_norm)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            pred_norm, _, _ = self.model(img_t, s_t, text_t, actions=None, is_pad=None)
        return pred_norm[0].float().cpu().numpy() * self.action_std + self.action_mean

    def get_step_action(
        self,
        obs: dict[str, Any],
        prompt_override: str | None = None,
        target_norm: tuple[float, float] | None = None,
    ) -> np.ndarray:
        prompt = prompt_override if prompt_override is not None else str(obs.get("prompt", ""))
        if prompt != self._last_prompt:
            self.clear_chunk_cache()
            self._last_prompt = prompt
            self._cached_target_norm = None

        if self.temporal_ensemble:
            chunk = self.predict_chunk(obs, prompt_override=prompt, target_norm=target_norm)
            self._history_preds.append((self._step_t, chunk))
            cutoff = self._step_t - self.cfg.chunk_size + 1
            self._history_preds = [(t0, c) for (t0, c) in self._history_preds if t0 >= cutoff]
            num = np.zeros(self.cfg.action_dim, dtype=np.float64)
            den = 0.0
            for t0, c in self._history_preds:
                off = self._step_t - t0
                if 0 <= off < len(c):
                    w = math.exp(-self.ensemble_m * off)
                    num += w * c[off]
                    den += w
            self._step_t += 1
            return (num / max(den, 1e-8)).astype(np.float32)

        if self._cached_chunk is None or self._chunk_cursor >= min(self.replan_every, len(self._cached_chunk)):
            self._cached_chunk = self.predict_chunk(obs, prompt_override=prompt, target_norm=target_norm)
            self._chunk_cursor = 0
        act = self._cached_chunk[self._chunk_cursor].copy()
        self._chunk_cursor += 1
        self._step_t += 1
        return act.astype(np.float32)

    def get_action(self, obs: dict[str, Any], horizon: int = 16, prompt_override: str | None = None) -> np.ndarray:
        chunk = self.predict_chunk(obs, prompt_override=prompt_override)
        if len(chunk) >= horizon:
            return chunk[:horizon].astype(np.float32)
        pad = np.repeat(chunk[-1:], horizon - len(chunk), axis=0)
        return np.concatenate([chunk, pad], axis=0).astype(np.float32)


class MoELangACTRunner:
    """Skill-routed Mixture-of-Experts runner pairing specialized Pick and Place ACT policies."""

    def __init__(
        self,
        pick_ckpt: str | Path,
        place_ckpt: str | Path,
        device: str = "cuda",
        replan_every: int = 32,
        text_encoder: TextEncoderCache | None = None,
    ) -> None:
        shared_enc = text_encoder or TextEncoderCache(device=device)
        self.pick_runner = LangACTPolicyRunner(
            pick_ckpt, device=device, replan_every=replan_every, text_encoder=shared_enc
        )
        self.place_runner = LangACTPolicyRunner(
            place_ckpt, device=device, replan_every=replan_every, text_encoder=shared_enc
        )
        self._active_skill: str | None = None

    def _select(self, obs: dict[str, Any], prompt_override: str | None = None) -> LangACTPolicyRunner:
        prompt = (prompt_override if prompt_override is not None else str(obs.get("prompt", ""))).lower()
        skill = "pick" if (": pick " in prompt or prompt.startswith("pick ")) else "place"
        if skill != self._active_skill:
            self.clear_chunk_cache()
            self._active_skill = skill
        return self.pick_runner if skill == "pick" else self.place_runner

    def reset(self) -> None:
        self.pick_runner.reset()
        self.place_runner.reset()
        self._active_skill = None

    def clear_chunk_cache(self) -> None:
        self.pick_runner.clear_chunk_cache()
        self.place_runner.clear_chunk_cache()

    def get_step_action(self, obs: dict[str, Any], prompt_override: str | None = None) -> np.ndarray:
        return self._select(obs, prompt_override).get_step_action(obs, prompt_override=prompt_override)

    def get_action(self, obs: dict[str, Any], horizon: int = 16, prompt_override: str | None = None) -> np.ndarray:
        return self._select(obs, prompt_override).get_action(obs, horizon=horizon, prompt_override=prompt_override)

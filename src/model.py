"""Configurable Transformer and ResNet chess policy networks (10M / 25M / 50M).

Takes (B, 8, 8, 18) board tensors and outputs (B, 1968) UCI move logits.
At inference time, illegal moves are masked to -inf using python-chess.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.encoding import (
    BOARD_SIZE,
    IDX_TO_MOVE,
    NUM_PLANES,
    VOCAB_SIZE,
    board_to_tensor,
    legal_move_mask,
)

TRANSFORMER_PRESETS: Dict[str, Dict[str, int]] = {
    "10M": {"d_model": 256, "n_heads": 8, "n_layers": 12, "d_ff": 1024},
    "25M": {"d_model": 384, "n_heads": 8, "n_layers": 14, "d_ff": 1536},
    "50M": {"d_model": 512, "n_heads": 8, "n_layers": 16, "d_ff": 2048},
}

RESNET_PRESETS: Dict[str, Dict[str, int]] = {
    "10M": {"channels": 128, "n_blocks": 16},
    "25M": {"channels": 192, "n_blocks": 24},
    "50M": {"channels": 256, "n_blocks": 32},
}


@dataclass
class ModelConfig:
    architecture: str = "transformer"  # "transformer" or "resnet"
    size: str = "10M"  # "10M", "25M", or "50M"
    dropout: float = 0.1
    in_planes: int = NUM_PLANES
    vocab_size: int = VOCAB_SIZE


class ChessTransformerPolicy(nn.Module):
    """64-square token Transformer encoder for chess move prediction."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.size not in TRANSFORMER_PRESETS:
            raise ValueError(
                f"Unknown size '{cfg.size}'. Choose from {list(TRANSFORMER_PRESETS)}"
            )
        p = TRANSFORMER_PRESETS[cfg.size]
        d_model = p["d_model"]

        self.square_proj = nn.Linear(cfg.in_planes, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, BOARD_SIZE * BOARD_SIZE, d_model) * 0.02)
        self.emb_drop = nn.Dropout(cfg.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=p["n_heads"],
            dim_feedforward=p["d_ff"],
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=p["n_layers"])
        self.norm = nn.LayerNorm(d_model)

        # Policy head: project each square token to 32 dims -> flatten (64*32=2048) -> vocab
        self.head_proj = nn.Linear(d_model, 32)
        self.policy_head = nn.Linear(BOARD_SIZE * BOARD_SIZE * 32, cfg.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 8, 8, 18) -> (B, 64, 18)
        b = x.shape[0]
        x = x.float().reshape(b, BOARD_SIZE * BOARD_SIZE, -1)
        h = self.square_proj(x) + self.pos_emb
        h = self.emb_drop(h)
        h = self.encoder(h)
        h = self.norm(h)
        h = F.gelu(self.head_proj(h)).reshape(b, -1)
        return self.policy_head(h)


class _ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(x + out, inplace=True)


class ChessResNetPolicy(nn.Module):
    """AlphaZero-style residual CNN policy network."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.size not in RESNET_PRESETS:
            raise ValueError(
                f"Unknown size '{cfg.size}'. Choose from {list(RESNET_PRESETS)}"
            )
        p = RESNET_PRESETS[cfg.size]
        ch = p["channels"]

        self.stem = nn.Sequential(
            nn.Conv2d(cfg.in_planes, ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[_ResBlock(ch) for _ in range(p["n_blocks"])])
        self.head_conv = nn.Sequential(
            nn.Conv2d(ch, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(32 * BOARD_SIZE * BOARD_SIZE, cfg.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 8, 8, 18) -> (B, 18, 8, 8)
        h = x.float().permute(0, 3, 1, 2).contiguous()
        h = self.stem(h)
        h = self.tower(h)
        h = self.head_conv(h).flatten(start_dim=1)
        return self.policy_fc(h)


def build_policy_model(cfg: ModelConfig) -> nn.Module:
    """Instantiate the configured Transformer or ResNet policy network."""
    arch = cfg.architecture.lower()
    if arch == "transformer":
        return ChessTransformerPolicy(cfg)
    if arch == "resnet":
        return ChessResNetPolicy(cfg)
    raise ValueError(f"Unknown architecture '{cfg.architecture}'. Use 'transformer' or 'resnet'.")


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class PolicyAgent:
    """Inference wrapper that masks illegal moves using python-chess."""

    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
        temperature: float = 1.0,
        name: str = "PolicyNet",
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.temperature = max(1e-4, float(temperature))
        self.name = name

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: Optional[torch.device] = None,
        temperature: float = 1.0,
    ) -> "PolicyAgent":
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        m_cfg = ModelConfig(**ckpt["model_config"])
        model = build_policy_model(m_cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(
            model=model,
            device=device,
            temperature=temperature,
            name=f"Policy-{m_cfg.architecture}-{m_cfg.size}",
        )

    @torch.inference_mode()
    def predict_top_k(
        self, board: chess.Board, k: int = 5
    ) -> List[Tuple[chess.Move, float]]:
        """Return top-k legal (chess.Move, probability) pairs."""
        tensor = torch.from_numpy(board_to_tensor(board)).unsqueeze(0).to(self.device)
        logits = self.model(tensor).squeeze(0)  # (VOCAB_SIZE,)

        mask = torch.from_numpy(legal_move_mask(board)).to(self.device)
        masked_logits = logits.masked_fill(~mask, float("-inf"))
        probs = F.softmax(masked_logits / self.temperature, dim=-1)

        n_legal = int(mask.sum().item())
        actual_k = min(k, n_legal)
        if actual_k == 0:
            return []

        top_probs, top_indices = torch.topk(probs, k=actual_k)
        results: List[Tuple[chess.Move, float]] = []
        for idx, prob in zip(top_indices.tolist(), top_probs.tolist()):
            move = chess.Move.from_uci(IDX_TO_MOVE[idx])
            results.append((move, float(prob)))
        return results

    def select_move(self, board: chess.Board) -> chess.Move:
        """Pick the highest-probability legal move."""
        top = self.predict_top_k(board, k=1)
        if not top:
            return next(iter(board.legal_moves))
        return top[0][0]

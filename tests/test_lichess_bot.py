"""Unit tests for Phase 7 annotated PGN logging (no torch/network required)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chess

from src.lichess_bot import save_annotated_pgn


@dataclass
class _StubCand:
    uci: str
    policy_prob: float
    stockfish_cp: float


def test_save_annotated_pgn(tmp_path: Path) -> None:
    moves = [chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")]
    cands = [
        _StubCand("e2e4", 0.55, 35.0),
        _StubCand("d2d4", 0.30, 30.0),
        _StubCand("g1f3", 0.10, 20.0),
    ]
    top3_str = ", ".join(
        f"{c.uci}({c.policy_prob * 100:.0f}%,{c.stockfish_cp / 100.0:+.2f})"
        for c in cands
    )
    comments = [f"eval=+0.35 | top3: {top3_str}", ""]

    out_pgn = tmp_path / "test_match.pgn"
    save_annotated_pgn(
        moves,
        comments,
        out_pgn,
        headers={"Event": "BOT Test", "White": "ChessAI [BOT]", "Black": "Human"},
    )
    text = out_pgn.read_text(encoding="utf-8")
    assert "[White \"ChessAI [BOT]\"]" in text
    assert "eval=+0.35 | top3: e2e4(55%,+0.35)" in text

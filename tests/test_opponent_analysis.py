"""Unit tests for Phase 6 opponent analysis."""

from __future__ import annotations

import io
import json
from pathlib import Path

import chess.pgn

from src.opponent_analysis import (
    analyze_games,
    parse_clock_seconds,
    write_opponent_report,
)


def test_parse_clock_seconds() -> None:
    assert parse_clock_seconds("[%clk 0:05:30]") == 330.0
    assert parse_clock_seconds("{ [%clk 0:00:12.5] }") == 12.5
    assert parse_clock_seconds("no clock here") is None


def test_analyze_games_and_report(tmp_path: Path) -> None:
    pgn1 = """[Event "Test"]
[White "OpponentUser"]
[Black "Someone"]
[Result "0-1"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 0-1
"""
    pgn2 = """[Event "Test"]
[White "OpponentUser"]
[Black "Someone2"]
[Result "0-1"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 0-1
"""
    pgn3 = """[Event "Test"]
[White "Someone3"]
[Black "OpponentUser"]
[Result "0-1"]

1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 0-1
"""
    games = [
        chess.pgn.read_game(io.StringIO(p))
        for p in (pgn1, pgn2, pgn3)
    ]
    games = [g for g in games if g is not None]

    summary, biases = analyze_games(
        games=games,
        target_username="OpponentUser",
        stockfish_path=None,
    )
    assert summary["games_analyzed"] == 3
    worst_w = summary["worst_openings_as_white"]
    assert len(worst_w) == 1  # type: ignore[arg-type]
    assert worst_w[0]["score"] == 0.0  # type: ignore[index]
    assert len(biases) > 0

    report_path = write_opponent_report(summary, biases, tmp_path)
    assert report_path.exists()
    assert (tmp_path / "opening_book_bias.json").exists()
    loaded_bias = json.loads((tmp_path / "opening_book_bias.json").read_text(encoding="utf-8"))
    assert len(loaded_bias) == len(biases)

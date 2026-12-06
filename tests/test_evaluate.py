"""Unit tests for Phase 3 baseline evaluation and Elo estimation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluate import (
    MatchLevelResult,
    RandomAgent,
    estimate_elo_mle,
    evaluate_vs_random,
    save_elo_progression_chart,
)


def test_random_agent_self_play() -> None:
    agent = RandomAgent(seed=7)
    res = evaluate_vs_random(agent, num_games=4, seed=11)
    assert res.games == 4
    assert res.wins + res.draws + res.losses == 4
    assert 0.0 <= res.score <= 1.0


def test_estimate_elo_mle_and_ci() -> None:
    # 50% against 1800, ~76% against 1600, ~24% against 2000 -> ~1800 Elo
    results = [
        MatchLevelResult("Stockfish-1600", 1600, 20, 15, 0, 5, 0.75),
        MatchLevelResult("Stockfish-1800", 1800, 20, 10, 0, 10, 0.50),
        MatchLevelResult("Stockfish-2000", 2000, 20, 5, 0, 15, 0.25),
    ]
    elo, ci_low, ci_high = estimate_elo_mle(results)
    assert 1750.0 <= elo <= 1850.0
    assert ci_low < elo < ci_high


def test_elo_progression_chart_creation(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    hist = tmp_path / "eval_history.jsonl"
    png = tmp_path / "elo_progression.png"
    rows = [
        {"step": 0, "elo": 400.0, "ci_low": 300.0, "ci_high": 500.0},
        {"step": 1000, "elo": 1200.0, "ci_low": 1120.0, "ci_high": 1280.0},
        {"step": 2000, "elo": 1550.0, "ci_low": 1480.0, "ci_high": 1620.0},
    ]
    hist.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    save_elo_progression_chart(hist, png)
    assert png.exists() and png.stat().st_size > 0

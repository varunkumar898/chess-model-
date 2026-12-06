"""Unit tests for Phase 5 hybrid engine."""

from __future__ import annotations

from typing import List, Tuple

import chess
import pytest

torch = pytest.importorskip("torch")

from src.engine import EngineConfig, HybridEngine, PolicyMCTS, cp_to_win_prob  # noqa: E402


class _DummyPolicy:
    def predict_top_k(
        self, board: chess.Board, k: int = 5
    ) -> List[Tuple[chess.Move, float]]:
        legal = list(board.legal_moves)[:k]
        if not legal:
            return []
        # Assign decreasing probabilities
        weights = [1.0 / (i + 1) for i in range(len(legal))]
        total = sum(weights)
        return [(m, w / total) for m, w in zip(legal, weights)]


def test_cp_to_win_prob() -> None:
    assert abs(cp_to_win_prob(0.0) - 0.5) < 1e-6
    assert cp_to_win_prob(400.0) > 0.9
    assert cp_to_win_prob(-400.0) < 0.1


def test_hybrid_engine_scoring_and_legality() -> None:
    policy = _DummyPolicy()
    cfg = EngineConfig(top_k=5, alpha=0.5, noise_cp=0.0)
    engine = HybridEngine(policy_agent=policy, stockfish_path=None, cfg=cfg)  # type: ignore[arg-type]

    # Stub Stockfish eval: give the 2nd legal move +500 cp
    board = chess.Board()
    legal = list(board.legal_moves)
    target_uci = legal[1].uci()

    def fake_eval(b: chess.Board, move: chess.Move) -> float:
        return 500.0 if move.uci() == target_uci else -100.0

    engine._evaluate_move_cp = fake_eval  # type: ignore[method-assign]
    chosen, info = engine.select_move_with_info(board)
    assert chosen in board.legal_moves
    assert chosen.uci() == target_uci
    assert len(info) == 5


def test_policy_mcts_smoke() -> None:
    mcts = PolicyMCTS(policy_agent=_DummyPolicy(), simulations=16)  # type: ignore[arg-type]
    board = chess.Board()
    move = mcts.select_move(board)
    assert move in board.legal_moves

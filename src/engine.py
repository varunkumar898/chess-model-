"""Hybrid neural policy + shallow Stockfish verification engine.

Selects moves by:
  1. Taking the policy network's top-K legal moves (default K=5).
  2. Evaluating each candidate with Stockfish at shallow depth (6-12).
  3. Combining policy probability and Stockfish win-probability with weight alpha:
       score = alpha * policy_prob + (1 - alpha) * stockfish_win_prob

Includes a strength dial (alpha, depth, noise_cp), a calibration sweep script
to hit a target Elo (e.g. 2100-2300), and an experimental PolicyMCTS mode.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import chess.engine
import yaml

from src.evaluate import (
    estimate_elo_mle,
    evaluate_vs_stockfish,
    find_stockfish_binary,
)
from src.model import PolicyAgent


def cp_to_win_prob(cp: float) -> float:
    """Convert centipawn evaluation to [0, 1] expected score."""
    clamped = max(-4000.0, min(4000.0, float(cp)))
    return 1.0 / (1.0 + 10.0 ** (-clamped / 400.0))


@dataclass
class CandidateEval:
    uci: str
    policy_prob: float
    stockfish_cp: float
    win_prob: float
    combined_score: float


@dataclass
class EngineConfig:
    top_k: int = 5
    search_depth: int = 8
    alpha: float = 0.5
    noise_cp: float = 0.0
    temperature: float = 1.0
    use_opening_book_bias: bool = False
    opening_book_bias_weight: float = 0.15
    stockfish_threads: int = 2
    stockfish_hash_mb: int = 128

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EngineConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        e = raw.get("engine", {})
        sf = raw.get("stockfish", {})
        return cls(
            top_k=int(e.get("top_k", 5)),
            search_depth=int(e.get("search_depth", 8)),
            alpha=float(e.get("alpha", 0.5)),
            noise_cp=float(e.get("noise_cp", 0.0)),
            temperature=float(e.get("temperature", 1.0)),
            use_opening_book_bias=bool(e.get("use_opening_book_bias", False)),
            opening_book_bias_weight=float(e.get("opening_book_bias_weight", 0.15)),
            stockfish_threads=int(sf.get("threads", 2)),
            stockfish_hash_mb=int(sf.get("hash_mb", 128)),
        )


class HybridEngine:
    """Neural policy + Stockfish verification chess engine."""

    def __init__(
        self,
        policy_agent: PolicyAgent,
        stockfish_path: Optional[str] = None,
        cfg: Optional[EngineConfig] = None,
        opening_book_moves: Optional[Dict[str, Dict[str, float]]] = None,
        seed: int = 42,
    ) -> None:
        self.policy = policy_agent
        self.cfg = cfg or EngineConfig()
        self.opening_book_moves = opening_book_moves or {}
        self._rng = random.Random(seed)
        self.name = (
            f"Hybrid(a={self.cfg.alpha:.2f},d={self.cfg.search_depth},"
            f"n={self.cfg.noise_cp:.0f})"
        )

        self._sf_engine: Optional[chess.engine.SimpleEngine] = None
        if stockfish_path is not None:
            self._sf_engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
            self._sf_engine.configure(
                {
                    "Threads": self.cfg.stockfish_threads,
                    "Hash": self.cfg.stockfish_hash_mb,
                }
            )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        config_path: str | Path = "src/config.yaml",
        stockfish_path: Optional[str] = None,
        alpha: Optional[float] = None,
        search_depth: Optional[int] = None,
        noise_cp: Optional[float] = None,
        opening_book_moves: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> "HybridEngine":
        cfg = EngineConfig.from_yaml(config_path)
        if alpha is not None:
            cfg.alpha = float(alpha)
        if search_depth is not None:
            cfg.search_depth = int(search_depth)
        if noise_cp is not None:
            cfg.noise_cp = float(noise_cp)

        with open(config_path, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f)
        sf_path = stockfish_path or find_stockfish_binary(
            raw_cfg.get("stockfish", {}).get("path")
        )
        policy = PolicyAgent.from_checkpoint(
            checkpoint_path, temperature=cfg.temperature
        )
        return cls(
            policy_agent=policy,
            stockfish_path=sf_path,
            cfg=cfg,
            opening_book_moves=opening_book_moves,
        )

    def _evaluate_move_cp(self, board: chess.Board, move: chess.Move) -> float:
        """Evaluate `move` in `board` from `board.turn`'s perspective in centipawns."""
        if self._sf_engine is None:
            return 0.0
        board.push(move)
        try:
            if board.is_checkmate():
                return 10000.0
            if board.is_stalemate() or board.is_insufficient_material():
                return 0.0
            info = self._sf_engine.analyse(
                board, chess.engine.Limit(depth=self.cfg.search_depth)
            )
            # Perspective is original player (opposite of current board.turn after push)
            pov_score = info["score"].pov(not board.turn)
            return float(pov_score.score(mate_score=10000))
        finally:
            board.pop()

    def select_move_with_info(
        self, board: chess.Board
    ) -> Tuple[chess.Move, List[CandidateEval]]:
        """Pick the best move and return per-candidate evaluation details."""
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available.")
        if len(legal_moves) == 1:
            m = legal_moves[0]
            return m, [CandidateEval(m.uci(), 1.0, 0.0, 0.5, 1.0)]

        top_k = self.policy.predict_top_k(board, k=self.cfg.top_k)
        pos_key = board.epd()
        book_prefs = (
            self.opening_book_moves.get(pos_key, {})
            if self.cfg.use_opening_book_bias
            else {}
        )

        candidates: List[CandidateEval] = []
        alpha = self.cfg.alpha

        for move, prob in top_k:
            cp = self._evaluate_move_cp(board, move)
            if self.cfg.noise_cp > 0:
                cp += self._rng.gauss(0.0, self.cfg.noise_cp)
            win_p = cp_to_win_prob(cp)
            bias = self.cfg.opening_book_bias_weight * book_prefs.get(move.uci(), 0.0)
            combined = alpha * prob + (1.0 - alpha) * win_p + bias
            candidates.append(
                CandidateEval(
                    uci=move.uci(),
                    policy_prob=round(prob, 4),
                    stockfish_cp=round(cp, 1),
                    win_prob=round(win_p, 4),
                    combined_score=round(combined, 4),
                )
            )

        candidates.sort(key=lambda c: c.combined_score, reverse=True)
        best_move = chess.Move.from_uci(candidates[0].uci)
        return best_move, candidates

    def select_move(self, board: chess.Board) -> chess.Move:
        """Select move implementing ChessAgent protocol."""
        move, _ = self.select_move_with_info(board)
        return move

    def close(self) -> None:
        if self._sf_engine is not None:
            self._sf_engine.quit()
            self._sf_engine = None

    def __enter__(self) -> "HybridEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class PolicyMCTS:
    """Experimental lightweight PUCT MCTS guided by the neural policy."""

    def __init__(
        self,
        policy_agent: PolicyAgent,
        simulations: int = 64,
        c_puct: float = 1.5,
    ) -> None:
        self.policy = policy_agent
        self.simulations = simulations
        self.c_puct = c_puct
        self.name = f"PolicyMCTS(sims={simulations})"

    def select_move(self, board: chess.Board) -> chess.Move:
        legal = list(board.legal_moves)
        if len(legal) <= 1:
            return legal[0]

        priors = dict(self.policy.predict_top_k(board, k=len(legal)))
        visits: Dict[chess.Move, int] = {m: 0 for m in priors}
        values: Dict[chess.Move, float] = {m: 0.0 for m in priors}

        total_n = 0
        for _ in range(self.simulations):
            best_m = max(
                priors.keys(),
                key=lambda m: (
                    (values[m] / visits[m] if visits[m] > 0 else 0.5)
                    + self.c_puct * priors[m] * math.sqrt(total_n + 1) / (1 + visits[m])
                ),
            )
            board.push(best_m)
            if board.is_checkmate():
                v = 1.0
            elif board.is_game_over(claim_draw=True):
                v = 0.5
            else:
                # 1-ply policy confidence proxy when no value head is present
                opp_top = self.policy.predict_top_k(board, k=1)
                v = 0.5 if not opp_top else (1.0 - opp_top[0][1] * 0.25)
            board.pop()

            visits[best_m] += 1
            values[best_m] += v
            total_n += 1

        return max(visits.keys(), key=lambda m: visits[m])


def calibrate_strength_dial(
    checkpoint_path: str | Path,
    config_path: str | Path = "src/config.yaml",
    alphas: Sequence[float] = (0.2, 0.5, 0.8),
    depths: Sequence[int] = (6, 8, 10),
    noise_levels: Sequence[float] = (0.0, 25.0),
    elo_levels: Sequence[int] = (1800, 2000, 2200),
    games_per_level: int = 10,
) -> List[Dict[str, object]]:
    """Sweep (alpha, depth, noise_cp) and estimate Elo for each configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)
    sf_cfg = raw_cfg.get("stockfish", {})
    sf_path = find_stockfish_binary(sf_cfg.get("path"))
    logs_dir = Path(raw_cfg.get("paths", {}).get("logs", "logs"))
    logs_dir.mkdir(parents=True, exist_ok=True)

    sweep_results: List[Dict[str, object]] = []
    for alpha in alphas:
        for depth in depths:
            for noise in noise_levels:
                with HybridEngine.from_checkpoint(
                    checkpoint_path=checkpoint_path,
                    config_path=config_path,
                    stockfish_path=sf_path,
                    alpha=alpha,
                    search_depth=depth,
                    noise_cp=noise,
                ) as engine:
                    res = evaluate_vs_stockfish(
                        agent=engine,
                        stockfish_path=sf_path,
                        elo_levels=elo_levels,
                        games_per_level=games_per_level,
                        movetime_ms=int(sf_cfg.get("eval_movetime_ms", 100)),
                    )
                elo, ci_low, ci_high = estimate_elo_mle(res)
                row = {
                    "alpha": alpha,
                    "depth": depth,
                    "noise_cp": noise,
                    "elo": round(elo, 1),
                    "ci_low": round(ci_low, 1),
                    "ci_high": round(ci_high, 1),
                    "levels": [asdict(r) for r in res],
                }
                sweep_results.append(row)
                print(
                    f"alpha={alpha:.2f} depth={depth} noise={noise:.0f} -> "
                    f"Elo={elo:.1f} [{ci_low:.1f}, {ci_high:.1f}]"
                )

    out_path = logs_dir / "calibration_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2)
    return sweep_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Engine & Strength Calibration")
    parser.add_argument("--checkpoint", required=True, help="Path to policy checkpoint.")
    parser.add_argument("--config", default="src/config.yaml")
    parser.add_argument("--calibrate", action="store_true", help="Run strength sweep.")
    parser.add_argument("--games", type=int, default=10, help="Games per Elo level.")
    args = parser.parse_args()

    if args.calibrate:
        calibrate_strength_dial(
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            games_per_level=args.games,
        )
    else:
        with HybridEngine.from_checkpoint(
            checkpoint_path=args.checkpoint, config_path=args.config
        ) as engine:
            board = chess.Board()
            move, info = engine.select_move_with_info(board)
            print("Selected move:", move.uci())
            for c in info:
                print(" ", c)


if __name__ == "__main__":
    main()

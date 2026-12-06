"""Baseline and model evaluation against RandomMover and Stockfish.

Plays N games (alternating colors) against:
  - A random legal-move baseline
  - Stockfish with UCI_LimitStrength=true at configurable UCI_Elo levels
    (1400, 1600, 1800, 2000, 2200) or Skill Levels (1, 3, 5, 8, 10)

Computes maximum-likelihood Elo with a 95% confidence interval, logs results
to /logs, and plots Elo progression vs training steps.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import chess
import chess.engine
import numpy as np
import yaml
from scipy.optimize import minimize_scalar


class ChessAgent(Protocol):
    """Protocol for any engine/agent evaluated by evaluate.py."""

    name: str

    def select_move(self, board: chess.Board) -> chess.Move:
        ...


class RandomAgent:
    """Uniformly random legal-move baseline."""

    def __init__(self, seed: int = 42) -> None:
        self.name = "RandomMover"
        self._rng = random.Random(seed)

    def select_move(self, board: chess.Board) -> chess.Move:
        legal = list(board.legal_moves)
        return self._rng.choice(legal)


@dataclass
class MatchLevelResult:
    opponent: str
    opponent_elo: Optional[int]
    games: int
    wins: int
    draws: int
    losses: int
    score: float  # (wins + 0.5 * draws) / games


def find_stockfish_binary(configured_path: Optional[str] = None) -> str:
    """Locate the Stockfish binary on Linux/Colab/Kaggle/Windows."""
    candidates = [
        configured_path,
        shutil.which("stockfish"),
        "/usr/games/stockfish",
        "/usr/bin/stockfish",
        "/usr/local/bin/stockfish",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return str(path)
    raise FileNotFoundError(
        "Stockfish binary not found. Install via `apt-get install stockfish` "
        "or set `stockfish.path` in src/config.yaml."
    )


def play_single_game(
    agent: ChessAgent,
    opponent_fn,
    agent_is_white: bool,
    max_plies: int = 300,
) -> float:
    """Play one game, returning score from `agent`'s perspective (1.0, 0.5, 0.0)."""
    board = chess.Board()

    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        is_agent_turn = (board.turn == chess.WHITE) == agent_is_white
        if is_agent_turn:
            move = agent.select_move(board)
        else:
            move = opponent_fn(board)

        if move not in board.legal_moves:
            # Illegal move forfeits the game
            return 0.0 if is_agent_turn else 1.0
        board.push(move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5
    agent_won = (outcome.winner == chess.WHITE) == agent_is_white
    return 1.0 if agent_won else 0.0


def evaluate_vs_random(
    agent: ChessAgent, num_games: int = 20, seed: int = 42
) -> MatchLevelResult:
    """Evaluate an agent against RandomMover with alternating colors."""
    rng_agent = RandomAgent(seed=seed)
    wins = draws = losses = 0

    for i in range(num_games):
        agent_is_white = (i % 2 == 0)
        res = play_single_game(agent, rng_agent.select_move, agent_is_white)
        if res == 1.0:
            wins += 1
        elif res == 0.5:
            draws += 1
        else:
            losses += 1

    score = (wins + 0.5 * draws) / max(1, num_games)
    return MatchLevelResult(
        opponent="RandomMover",
        opponent_elo=None,
        games=num_games,
        wins=wins,
        draws=draws,
        losses=losses,
        score=score,
    )


def evaluate_vs_stockfish(
    agent: ChessAgent,
    stockfish_path: str,
    elo_levels: Sequence[int] = (1400, 1600, 1800, 2000, 2200),
    games_per_level: int = 20,
    movetime_ms: int = 100,
    threads: int = 2,
    hash_mb: int = 128,
) -> List[MatchLevelResult]:
    """Evaluate an agent against Stockfish at each UCI_Elo level."""
    results: List[MatchLevelResult] = []
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": threads, "Hash": hash_mb})
    limit = chess.engine.Limit(time=movetime_ms / 1000.0)

    try:
        for elo in elo_levels:
            engine.configure({"UCI_LimitStrength": True, "UCI_Elo": int(elo)})
            wins = draws = losses = 0

            def sf_move(board: chess.Board) -> chess.Move:
                res = engine.play(board, limit)
                return res.move

            for i in range(games_per_level):
                agent_is_white = (i % 2 == 0)
                score_g = play_single_game(agent, sf_move, agent_is_white)
                if score_g == 1.0:
                    wins += 1
                elif score_g == 0.5:
                    draws += 1
                else:
                    losses += 1

            score = (wins + 0.5 * draws) / max(1, games_per_level)
            results.append(
                MatchLevelResult(
                    opponent=f"Stockfish-{elo}",
                    opponent_elo=int(elo),
                    games=games_per_level,
                    wins=wins,
                    draws=draws,
                    losses=losses,
                    score=score,
                )
            )
    finally:
        engine.quit()

    return results


def estimate_elo_mle(
    level_results: Sequence[MatchLevelResult],
) -> Tuple[float, float, float]:
    """Estimate Elo and 95% CI from match results against known-Elo opponents.

    Uses logistic Elo model: E(score) = 1 / (1 + 10^((opp_elo - R) / 400)).
    Returns (elo_estimate, ci_low, ci_high).
    """
    rated = [r for r in level_results if r.opponent_elo is not None and r.games > 0]
    if not rated:
        return 0.0, 0.0, 0.0

    # Handle extreme 0% or 100% total scores gracefully with a small prior
    total_games = sum(r.games for r in rated)
    total_points = sum(r.wins + 0.5 * r.draws for r in rated)
    if total_points == 0.0:
        min_opp = min(r.opponent_elo for r in rated)  # type: ignore[type-var]
        return float(min_opp - 400), float(min_opp - 600), float(min_opp - 200)
    if total_points == float(total_games):
        max_opp = max(r.opponent_elo for r in rated)  # type: ignore[type-var]
        return float(max_opp + 400), float(max_opp + 200), float(max_opp + 600)

    def neg_log_likelihood(rating: float) -> float:
        nll = 0.0
        for r in rated:
            exp_score = 1.0 / (1.0 + 10.0 ** ((r.opponent_elo - rating) / 400.0))  # type: ignore[operator]
            exp_score = min(max(exp_score, 1e-9), 1.0 - 1e-9)
            pts = r.wins + 0.5 * r.draws
            losses_pts = r.games - pts
            nll -= pts * math.log(exp_score) + losses_pts * math.log(1.0 - exp_score)
        return nll

    opt = minimize_scalar(neg_log_likelihood, bounds=(400.0, 3200.0), method="bounded")
    elo_hat = float(opt.x)

    # Fisher information for 95% confidence interval
    k = math.log(10.0) / 400.0
    fisher_info = 0.0
    for r in rated:
        p = 1.0 / (1.0 + 10.0 ** ((r.opponent_elo - elo_hat) / 400.0))  # type: ignore[operator]
        fisher_info += r.games * (k ** 2) * p * (1.0 - p)

    se = 1.0 / math.sqrt(max(fisher_info, 1e-9))
    ci_half = 1.96 * se
    return elo_hat, elo_hat - ci_half, elo_hat + ci_half


def save_elo_progression_chart(
    history_jsonl: Path, output_png: Path
) -> None:
    """Plot Elo (with 95% CI error bars) vs training steps from eval_history.jsonl."""
    if not history_jsonl.exists():
        return
    import matplotlib.pyplot as plt
    steps, elos, lows, highs = [], [], [], []
    with open(history_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if "step" in rec and "elo" in rec:
                steps.append(rec["step"])
                elos.append(rec["elo"])
                lows.append(rec["elo"] - rec.get("ci_low", rec["elo"]))
                highs.append(rec.get("ci_high", rec["elo"]) - rec["elo"])

    if not steps:
        return

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    plt.errorbar(
        steps, elos, yerr=[lows, highs], fmt="-o", capsize=4, linewidth=2
    )
    plt.title("Engine Elo Progression vs Training Steps")
    plt.xlabel("Training Step")
    plt.ylabel("Estimated Elo (vs Stockfish UCI_Elo)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_png, dpi=150)
    plt.close()


def run_evaluation(
    agent: ChessAgent,
    config_path: str | Path = "src/config.yaml",
    step: int = 0,
    games_per_level: Optional[int] = None,
    skip_stockfish: bool = False,
) -> Dict[str, object]:
    """Run full evaluation suite, log to /logs, and update Elo progression plot."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sf_cfg = cfg.get("stockfish", {})
    logs_dir = Path(cfg.get("paths", {}).get("logs", "logs"))
    logs_dir.mkdir(parents=True, exist_ok=True)

    n_games = int(games_per_level or sf_cfg.get("eval_games_per_level", 20))
    results: List[MatchLevelResult] = []

    rand_res = evaluate_vs_random(agent, num_games=n_games)
    results.append(rand_res)

    if not skip_stockfish:
        sf_path = find_stockfish_binary(sf_cfg.get("path"))
        sf_results = evaluate_vs_stockfish(
            agent=agent,
            stockfish_path=sf_path,
            elo_levels=sf_cfg.get("uci_elo_levels", [1400, 1600, 1800, 2000, 2200]),
            games_per_level=n_games,
            movetime_ms=int(sf_cfg.get("eval_movetime_ms", 100)),
            threads=int(sf_cfg.get("threads", 2)),
            hash_mb=int(sf_cfg.get("hash_mb", 128)),
        )
        results.extend(sf_results)

    elo_hat, ci_low, ci_high = estimate_elo_mle(results)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent": agent.name,
        "step": step,
        "elo": round(elo_hat, 1),
        "ci_low": round(ci_low, 1),
        "ci_high": round(ci_high, 1),
        "levels": [asdict(r) for r in results],
    }

    history_path = logs_dir / "eval_history.jsonl"
    with open(history_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    save_elo_progression_chart(history_path, logs_dir / "elo_progression.png")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate chess agent Elo.")
    parser.add_argument("--config", default="src/config.yaml")
    parser.add_argument(
        "--agent",
        choices=["random", "policy"],
        default="random",
        help="Agent type to evaluate.",
    )
    parser.add_argument("--checkpoint", default=None, help="Path to policy checkpoint.")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--games", type=int, default=None)
    parser.add_argument("--skip-stockfish", action="store_true")
    args = parser.parse_args()

    if args.agent == "random":
        agent: ChessAgent = RandomAgent()
    else:
        if not args.checkpoint:
            raise ValueError("--checkpoint is required when --agent policy")
        from src.model import PolicyAgent

        agent = PolicyAgent.from_checkpoint(args.checkpoint)

    summary = run_evaluation(
        agent=agent,
        config_path=args.config,
        step=args.step,
        games_per_level=args.games,
        skip_stockfish=args.skip_stockfish,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

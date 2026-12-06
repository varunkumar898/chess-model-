"""Lichess BOT API runner with per-move PGN annotation for video analysis.

Connects to Lichess using an API token from an environment variable
(default: LICHESS_API_TOKEN), verifies the account has BOT status, accepts
standard challenges, plays moves using HybridEngine, and saves every game
as an annotated PGN with Stockfish eval and the model's top-3 candidates.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import chess
import chess.pgn
import requests
import yaml

if TYPE_CHECKING:
    from src.engine import CandidateEval, HybridEngine

LICHESS_API = "https://lichess.org/api"


def format_candidates_comment(candidates: List[CandidateEval]) -> str:
    """Format Stockfish eval and model top-3 candidates for PGN comments."""
    if not candidates:
        return ""
    best = candidates[0]
    eval_pawns = best.stockfish_cp / 100.0
    top3 = ", ".join(
        f"{c.uci}({c.policy_prob * 100:.0f}%,{c.stockfish_cp / 100.0:+.2f})"
        for c in candidates[:3]
    )
    return f"eval={eval_pawns:+.2f} | top3: {top3}"


def save_annotated_pgn(
    board_moves: List[chess.Move],
    move_comments: List[str],
    output_path: Path,
    headers: Optional[Dict[str, str]] = None,
) -> Path:
    """Write a complete game PGN with per-move eval and top-3 comments."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    game = chess.pgn.Game()
    if headers:
        for k, v in headers.items():
            game.headers[k] = v

    node = game
    for move, comment in zip(board_moves, move_comments):
        node = node.add_variation(move)
        if comment:
            node.comment = comment

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    output_path.write_text(game.accept(exporter) + "\n", encoding="utf-8")
    return output_path


class LichessBot:
    """Lichess BOT API client powered by HybridEngine."""

    def __init__(
        self,
        token: str,
        engine: HybridEngine,
        accept_variants: Optional[List[str]] = None,
        accept_time_controls: Optional[List[str]] = None,
        max_concurrent_games: int = 1,
        log_pgn_dir: str | Path = "logs/match_pgns",
    ) -> None:
        if not token:
            raise ValueError("Lichess API token is empty. Set LICHESS_API_TOKEN.")
        self.token = token
        self.engine = engine
        self.accept_variants = set(accept_variants or ["standard"])
        self.accept_time_controls = set(
            accept_time_controls or ["blitz", "rapid", "classical"]
        )
        self.max_concurrent_games = max_concurrent_games
        self.log_pgn_dir = Path(log_pgn_dir)
        self.log_pgn_dir.mkdir(parents=True, exist_ok=True)

        self._headers = {"Authorization": f"Bearer {self.token}"}
        self._active_games: Dict[str, threading.Thread] = {}
        self._lock = threading.Lock()
        self.bot_username = ""

    def verify_bot_account(self) -> str:
        """Verify the token belongs to a Lichess BOT account."""
        resp = requests.get(f"{LICHESS_API}/account", headers=self._headers, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        username = data.get("username", "")
        title = data.get("title", "")
        if title != "BOT":
            raise PermissionError(
                f"Account '{username}' has title='{title}', not 'BOT'. "
                "Upgrade to a Lichess BOT account via POST /api/bot/account/upgrade "
                "before running automated play."
            )
        self.bot_username = username
        print(f"Verified Lichess BOT account: {self.bot_username} [BOT]")
        return username

    def _should_accept_challenge(self, challenge: Dict[str, object]) -> bool:
        variant = str(challenge.get("variant", {}).get("key", ""))  # type: ignore[union-attr]
        speed = str(challenge.get("speed", ""))
        if variant not in self.accept_variants:
            return False
        if speed not in self.accept_time_controls:
            return False
        with self._lock:
            if len(self._active_games) >= self.max_concurrent_games:
                return False
        return True

    def _post(self, path: str) -> None:
        resp = requests.post(f"{LICHESS_API}{path}", headers=self._headers, timeout=15)
        resp.raise_for_status()

    def _play_game(self, game_id: str) -> None:
        url = f"{LICHESS_API}/bot/game/stream/{game_id}"
        moves_played: List[chess.Move] = []
        comments: List[str] = []
        bot_is_white: Optional[bool] = None
        white_name = "White"
        black_name = "Black"
        result_str = "*"

        try:
            with requests.get(url, headers=self._headers, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    event = json.loads(raw_line.decode("utf-8"))
                    etype = event.get("type")

                    if etype == "gameFull":
                        w = event.get("white", {})
                        b = event.get("black", {})
                        white_name = w.get("name", "White")
                        black_name = b.get("name", "Black")
                        bot_is_white = white_name.lower() == self.bot_username.lower()
                        state = event.get("state", {})
                    elif etype == "gameState":
                        state = event
                    else:
                        continue

                    status = state.get("status", "started")
                    uci_moves = [m for m in state.get("moves", "").split() if m]

                    board = chess.Board()
                    for m_uci in uci_moves:
                        board.push_uci(m_uci)

                    # Sync recorded moves
                    while len(moves_played) < len(uci_moves):
                        idx = len(moves_played)
                        moves_played.append(chess.Move.from_uci(uci_moves[idx]))
                        comments.append("")

                    if status != "started":
                        winner = state.get("winner")
                        if winner == "white":
                            result_str = "1-0"
                        elif winner == "black":
                            result_str = "0-1"
                        elif status in {"draw", "stalemate", "insufficientMaterial"}:
                            result_str = "1/2-1/2"
                        break

                    if bot_is_white is not None and not board.is_game_over():
                        is_our_turn = (board.turn == chess.WHITE) == bot_is_white
                        if is_our_turn:
                            move, candidates = self.engine.select_move_with_info(board)
                            self._post(f"/bot/game/{game_id}/move/{move.uci()}")
                            moves_played.append(move)
                            comments.append(format_candidates_comment(candidates))
        finally:
            headers = {
                "Event": f"Lichess BOT Match ({game_id})",
                "Site": f"https://lichess.org/{game_id}",
                "Date": datetime.now(timezone.utc).strftime("%Y.%m.%d"),
                "White": white_name,
                "Black": black_name,
                "Result": result_str,
                "WhiteType": "program" if bot_is_white else "human",
                "BlackType": "human" if bot_is_white else "program",
            }
            pgn_path = self.log_pgn_dir / f"{game_id}.pgn"
            save_annotated_pgn(moves_played, comments, pgn_path, headers=headers)
            print(f"Saved annotated match PGN: {pgn_path}")
            with self._lock:
                self._active_games.pop(game_id, None)

    def run_forever(self) -> None:
        """Listen to Lichess event stream, accept challenges, and play games."""
        self.verify_bot_account()
        print("Listening for Lichess challenges...")
        while True:
            try:
                with requests.get(
                    f"{LICHESS_API}/stream/event",
                    headers=self._headers,
                    stream=True,
                    timeout=90,
                ) as resp:
                    resp.raise_for_status()
                    for raw_line in resp.iter_lines():
                        if not raw_line:
                            continue
                        event = json.loads(raw_line.decode("utf-8"))
                        etype = event.get("type")

                        if etype == "challenge":
                            ch = event.get("challenge", {})
                            cid = ch.get("id", "")
                            if self._should_accept_challenge(ch):
                                self._post(f"/challenge/{cid}/accept")
                            else:
                                self._post(f"/challenge/{cid}/decline")
                        elif etype == "gameStart":
                            gid = event.get("game", {}).get("id", "")
                            if gid:
                                t = threading.Thread(
                                    target=self._play_game, args=(gid,), daemon=True
                                )
                                with self._lock:
                                    self._active_games[gid] = t
                                t.start()
            except Exception as exc:
                print(f"Stream interrupted ({exc}); reconnecting in 5s...")
                time.sleep(5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lichess BOT with HybridEngine.")
    parser.add_argument("--config", default="src/config.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to policy checkpoint.")
    parser.add_argument(
        "--opening-bias",
        default=None,
        help="Optional path to data/opponent/opening_book_bias.json",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bot_cfg = cfg.get("lichess_bot", {})
    env_var = bot_cfg.get("token_env_var", "LICHESS_API_TOKEN")
    token = os.environ.get(env_var, "")
    if not token:
        raise EnvironmentError(
            f"Environment variable '{env_var}' is not set. "
            "Never hardcode API tokens; export it or load via Colab userdata."
        )

    book_moves = None
    if args.opening_bias and Path(args.opening_bias).exists():
        book_moves = json.loads(Path(args.opening_bias).read_text(encoding="utf-8"))

    from src.engine import HybridEngine

    with HybridEngine.from_checkpoint(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        opening_book_moves=book_moves,
    ) as engine:
        bot = LichessBot(
            token=token,
            engine=engine,
            accept_variants=bot_cfg.get("accept_variants"),
            accept_time_controls=bot_cfg.get("accept_time_controls"),
            max_concurrent_games=int(bot_cfg.get("max_concurrent_games", 1)),
            log_pgn_dir=bot_cfg.get("log_pgn_dir", "logs/match_pgns"),
        )
        bot.run_forever()


if __name__ == "__main__":
    main()

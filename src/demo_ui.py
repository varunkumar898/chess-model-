"""Local over-the-board-style web UI & CLI for recorded AI-vs-human demo games.

Uses python-chess + chess.svg to render an interactive local board in your
browser (clearly labeled as an AI opponent), displays the engine's top-3
candidates and eval, and saves an annotated PGN on game completion.
"""

from __future__ import annotations

import argparse
import html
import json
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import List, Optional

import chess
import chess.svg

from src.engine import CandidateEval, HybridEngine
from src.lichess_bot import format_candidates_comment, save_annotated_pgn


class DemoMatchState:
    """Holds the state of a local AI-vs-human demo game."""

    def __init__(
        self,
        engine: HybridEngine,
        human_is_white: bool = True,
        log_dir: Path = Path("logs/match_pgns"),
    ) -> None:
        self.engine = engine
        self.human_is_white = human_is_white
        self.log_dir = log_dir
        self.board = chess.Board()
        self.moves: List[chess.Move] = []
        self.comments: List[str] = []
        self.last_candidates: List[CandidateEval] = []
        self.status_msg = "Your move (AI-vs-Human Demo — Engine is clearly labeled as AI)."

        if not self.human_is_white:
            self._play_ai_turn()

    def _play_ai_turn(self) -> None:
        if self.board.is_game_over():
            return
        move, candidates = self.engine.select_move_with_info(self.board)
        self.board.push(move)
        self.moves.append(move)
        self.comments.append(format_candidates_comment(candidates))
        self.last_candidates = candidates
        self.status_msg = f"AI played {move.uci()} | {self.comments[-1]}"
        if self.board.is_game_over():
            self._save_pgn()

    def apply_human_move(self, move_str: str) -> str:
        if self.board.is_game_over():
            return "Game is already over."
        move_str = move_str.strip()
        try:
            move = self.board.parse_san(move_str)
        except ValueError:
            try:
                move = chess.Move.from_uci(move_str)
                if move not in self.board.legal_moves:
                    raise ValueError("Illegal move")
            except ValueError:
                return f"Invalid or illegal move: '{move_str}'. Try SAN (e.g. e4, Nf3) or UCI (e2e4)."

        self.board.push(move)
        self.moves.append(move)
        self.comments.append("")
        if self.board.is_game_over():
            self._save_pgn()
            return f"Game over: {self.board.result()}"
        self._play_ai_turn()
        return self.status_msg

    def _save_pgn(self) -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out = self.log_dir / f"demo_{ts}.pgn"
        headers = {
            "Event": "AI vs Human Demo Match",
            "Date": datetime.now(timezone.utc).strftime("%Y.%m.%d"),
            "White": "Human" if self.human_is_white else f"ChessAI ({self.engine.name})",
            "Black": f"ChessAI ({self.engine.name})" if self.human_is_white else "Human",
            "Result": self.board.result() if self.board.is_game_over() else "*",
        }
        return save_annotated_pgn(self.moves, self.comments, out, headers=headers)


def run_cli_demo(state: DemoMatchState) -> None:
    """Fallback terminal board demo."""
    while not state.board.is_game_over():
        print("\n" + str(state.board))
        print(state.status_msg)
        user_in = input("Enter move (SAN or UCI, or 'quit'): ").strip()
        if user_in.lower() in {"quit", "exit"}:
            break
        msg = state.apply_human_move(user_in)
        print(msg)
    pgn_path = state._save_pgn()
    print(f"Final result: {state.board.result()} | Saved PGN: {pgn_path}")


def run_web_demo(state: DemoMatchState, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Serve a clean local SVG board viewer for over-the-board-style recording."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/move":
                qs = urllib.parse.parse_qs(parsed.query)
                mv = qs.get("m", [""])[0]
                if mv:
                    state.status_msg = state.apply_human_move(mv)
                self.send_response(303)
                self.send_header("Location", "/")
                self.end_headers()
                return

            last_mv = state.moves[-1] if state.moves else None
            svg = chess.svg.board(
                state.board,
                lastmove=last_mv,
                flipped=not state.human_is_white,
                size=480,
            )
            cands_html = "".join(
                f"<li><code>{html.escape(c.uci)}</code> — policy={c.policy_prob*100:.1f}%, "
                f"sf={c.stockfish_cp/100:+.2f}, score={c.combined_score:.3f}</li>"
                for c in state.last_candidates[:5]
            )
            page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Chess AI Demo</title>
<style>body{{font-family:system-ui,sans-serif;max-width:760px;margin:24px auto;background:#111;color:#eee;}}
input,button{{padding:8px 12px;font-size:15px;}} .box{{background:#1d1d1d;padding:12px;border-radius:8px;margin-top:12px;}}</style>
</head><body>
<h2>Chess AI Demo <small>(AI Opponent: {html.escape(state.engine.name)})</small></h2>
<div>{svg}</div>
<div class="box"><strong>Status:</strong> {html.escape(state.status_msg)}</div>
<form action="/move" method="get" style="margin-top:12px;">
  <input name="m" placeholder="Enter move (e.g. e4 or e2e4)" autofocus />
  <button type="submit">Play Move</button>
</form>
<div class="box"><strong>Last AI Top Candidates:</strong><ul>{cands_html}</ul></div>
</body></html>"""
            body = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args) -> None:
            return

    server = HTTPServer((host, port), Handler)
    print(f"Local Chess AI Demo running at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local AI-vs-Human Demo UI.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="src/config.yaml")
    parser.add_argument("--opening-bias", default=None)
    parser.add_argument("--play-black", action="store_true")
    parser.add_argument("--cli", action="store_true", help="Use terminal UI instead of web UI.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    book_moves = None
    if args.opening_bias and Path(args.opening_bias).exists():
        book_moves = json.loads(Path(args.opening_bias).read_text(encoding="utf-8"))

    with HybridEngine.from_checkpoint(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        opening_book_moves=book_moves,
    ) as engine:
        state = DemoMatchState(engine=engine, human_is_white=not args.play_black)
        if args.cli:
            run_cli_demo(state)
        else:
            run_web_demo(state, port=args.port)


if __name__ == "__main__":
    main()

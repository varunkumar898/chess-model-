"""Opponent preparation and weakness analysis via Chess.com & Lichess APIs.

Downloads public games for a target username (respecting rate limits and
User-Agent headers), analyzes opening repertoire (first 8 moves), win/loss by
opening, Stockfish blunder rate (>200 cp swings), tactical misses, endgame
performance, and time-trouble habits.

Outputs:
  - data/opponent/opponent_report.md (one-page scouting report)
  - data/opponent/opening_book_bias.json (EPD -> move biases for HybridEngine)
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import chess.engine
import chess.pgn
import requests
import yaml

from src.evaluate import find_stockfish_binary

CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")


@dataclass
class OpeningStats:
    line: str
    color: str
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0

    @property
    def win_rate(self) -> float:
        return (self.wins + 0.5 * self.draws) / max(1, self.games)


def _request_with_rate_limit(
    url: str,
    headers: Dict[str, str],
    params: Optional[Dict[str, str]] = None,
    sleep_sec: float = 0.5,
) -> requests.Response:
    """Perform GET request with polite delay and 429 retry handling."""
    time.sleep(sleep_sec)
    for attempt in range(3):
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", "5"))
            time.sleep(retry_after + attempt)
            continue
        resp.raise_for_status()
        return resp
    resp.raise_for_status()
    return resp


def fetch_chesscom_games(
    username: str,
    user_agent: str,
    max_months: int = 6,
) -> List[chess.pgn.Game]:
    """Fetch recent public games from Chess.com Published-Data API."""
    username_clean = username.strip().lower()
    headers = {"User-Agent": user_agent}
    archives_url = f"https://api.chess.com/pub/player/{username_clean}/games/archives"
    resp = _request_with_rate_limit(archives_url, headers=headers)
    archives: List[str] = resp.json().get("archives", [])[-max_months:]

    games: List[chess.pgn.Game] = []
    for month_url in reversed(archives):
        m_resp = _request_with_rate_limit(month_url, headers=headers, sleep_sec=0.6)
        for item in m_resp.json().get("games", []):
            pgn_str = item.get("pgn")
            if not pgn_str:
                continue
            g = chess.pgn.read_game(io.StringIO(pgn_str))
            if g is not None:
                games.append(g)
    return games


def fetch_lichess_games(
    username: str,
    user_agent: str,
    max_games: int = 200,
) -> List[chess.pgn.Game]:
    """Fetch recent public games from Lichess API."""
    url = f"https://lichess.org/api/games/user/{username.strip()}"
    headers = {"User-Agent": user_agent, "Accept": "application/x-chess-pgn"}
    params = {
        "max": str(max_games),
        "clocks": "true",
        "opening": "true",
        "perfType": "blitz,rapid,classical",
    }
    resp = _request_with_rate_limit(url, headers=headers, params=params, sleep_sec=0.5)
    stream = io.StringIO(resp.text)
    games: List[chess.pgn.Game] = []
    while True:
        g = chess.pgn.read_game(stream)
        if g is None:
            break
        games.append(g)
    return games


def parse_clock_seconds(comment: str) -> Optional[float]:
    """Extract remaining clock in seconds from a PGN [%clk H:MM:SS] comment."""
    if not comment:
        return None
    m = CLK_RE.search(comment)
    if not m:
        return None
    hours, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return hours * 3600.0 + mins * 60.0 + secs


def _is_endgame(board: chess.Board) -> bool:
    """Heuristic endgame check: <= 10 non-king pieces on the board."""
    non_kings = sum(
        len(board.pieces(pt, c))
        for c in (chess.WHITE, chess.BLACK)
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    return non_kings <= 10


def analyze_games(
    games: List[chess.pgn.Game],
    target_username: str,
    stockfish_path: Optional[str] = None,
    blunder_threshold_cp: int = 200,
    max_opening_moves: int = 8,
    eval_depth: int = 8,
    max_analyzed_games: int = 100,
) -> Tuple[Dict[str, object], Dict[str, Dict[str, float]]]:
    """Analyze opponent openings, blunders, endgames, and time-trouble habits."""
    target_lower = target_username.strip().lower()
    openings: Dict[Tuple[str, str], OpeningStats] = {}
    book_biases: Dict[str, Dict[str, float]] = defaultdict(dict)

    total_moves_checked = 0
    total_blunders = 0
    opening_blunders = 0
    middlegame_blunders = 0
    endgame_blunders = 0

    endgame_games = 0
    endgame_score_sum = 0.0

    low_time_moves = 0
    low_time_blunders = 0
    normal_time_moves = 0
    normal_time_blunders = 0

    engine: Optional[chess.engine.SimpleEngine] = None
    if stockfish_path:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        engine.configure({"Threads": 2, "Hash": 128})

    try:
        for idx, game in enumerate(games[:max_analyzed_games]):
            white_name = game.headers.get("White", "").strip().lower()
            black_name = game.headers.get("Black", "").strip().lower()
            if target_lower == white_name:
                target_color = chess.WHITE
            elif target_lower == black_name:
                target_color = chess.BLACK
            else:
                continue

            result = game.headers.get("Result", "*")
            if result == "1-0":
                score = 1.0 if target_color == chess.WHITE else 0.0
            elif result == "0-1":
                score = 1.0 if target_color == chess.BLACK else 0.0
            elif result == "1/2-1/2":
                score = 0.5
            else:
                continue

            color_label = "White" if target_color == chess.WHITE else "Black"
            board = game.board()
            opening_sans: List[str] = []
            opening_epd_moves: List[Tuple[str, str]] = []

            node = game
            prev_cp: Optional[float] = None
            reached_endgame = False

            while node.variations:
                next_node = node.variation(0)
                move = next_node.move
                ply = board.ply()

                if ply < max_opening_moves * 2:
                    opening_sans.append(board.san(move))
                    if board.turn != target_color:
                        # Engine's move when playing against target
                        opening_epd_moves.append((board.epd(), move.uci()))

                is_target_move = (board.turn == target_color)
                if _is_endgame(board):
                    reached_endgame = True

                clk_sec = parse_clock_seconds(next_node.comment)

                # Evaluate before/after target's moves with Stockfish
                if engine is not None and is_target_move and ply >= 8:
                    if prev_cp is None:
                        info_before = engine.analyse(
                            board, chess.engine.Limit(depth=eval_depth)
                        )
                        prev_cp = float(
                            info_before["score"].pov(target_color).score(mate_score=10000)
                        )
                    board.push(move)
                    info_after = engine.analyse(
                        board, chess.engine.Limit(depth=eval_depth)
                    )
                    after_cp = float(
                        info_after["score"].pov(target_color).score(mate_score=10000)
                    )
                    drop = prev_cp - after_cp
                    prev_cp = None

                    total_moves_checked += 1
                    is_blunder = drop >= blunder_threshold_cp
                    if is_blunder:
                        total_blunders += 1
                        if ply < 16:
                            opening_blunders += 1
                        elif _is_endgame(board):
                            endgame_blunders += 1
                        else:
                            middlegame_blunders += 1

                    if clk_sec is not None:
                        if clk_sec < 30.0:
                            low_time_moves += 1
                            if is_blunder:
                                low_time_blunders += 1
                        else:
                            normal_time_moves += 1
                            if is_blunder:
                                normal_time_blunders += 1
                else:
                    board.push(move)
                    prev_cp = None

                node = next_node

            if reached_endgame:
                endgame_games += 1
                endgame_score_sum += score

            line_key = " ".join(opening_sans[:6]) or "(empty)"
            stat_key = (color_label, line_key)
            if stat_key not in openings:
                openings[stat_key] = OpeningStats(line=line_key, color=color_label)
            st = openings[stat_key]
            st.games += 1
            if score == 1.0:
                st.wins += 1
            elif score == 0.5:
                st.draws += 1
            else:
                st.losses += 1

            # Record opening bias toward lines where opponent lost
            if score == 0.0:
                for epd, uci in opening_epd_moves:
                    book_biases[epd][uci] = round(
                        min(1.0, book_biases[epd].get(uci, 0.0) + 0.25), 3
                    )
    finally:
        if engine is not None:
            engine.quit()

    worst_white = sorted(
        [s for s in openings.values() if s.color == "White" and s.games >= 2],
        key=lambda s: (s.win_rate, -s.games),
    )[:5]
    worst_black = sorted(
        [s for s in openings.values() if s.color == "Black" and s.games >= 2],
        key=lambda s: (s.win_rate, -s.games),
    )[:5]

    summary: Dict[str, object] = {
        "username": target_username,
        "games_analyzed": min(len(games), max_analyzed_games),
        "moves_checked": total_moves_checked,
        "blunder_rate": round(total_blunders / max(1, total_moves_checked), 4),
        "blunders_by_phase": {
            "opening": opening_blunders,
            "middlegame": middlegame_blunders,
            "endgame": endgame_blunders,
        },
        "endgame": {
            "games_reaching_endgame": endgame_games,
            "score": round(endgame_score_sum / max(1, endgame_games), 3),
        },
        "time_trouble": {
            "low_time_moves_under_30s": low_time_moves,
            "low_time_blunder_rate": round(
                low_time_blunders / max(1, low_time_moves), 4
            ),
            "normal_time_blunder_rate": round(
                normal_time_blunders / max(1, normal_time_moves), 4
            ),
        },
        "worst_openings_as_white": [
            {
                "line": s.line,
                "games": s.games,
                "w_d_l": f"{s.wins}/{s.draws}/{s.losses}",
                "score": round(s.win_rate, 3),
            }
            for s in worst_white
        ],
        "worst_openings_as_black": [
            {
                "line": s.line,
                "games": s.games,
                "w_d_l": f"{s.wins}/{s.draws}/{s.losses}",
                "score": round(s.win_rate, 3),
            }
            for s in worst_black
        ],
    }
    return summary, dict(book_biases)


def write_opponent_report(
    summary: Dict[str, object],
    book_biases: Dict[str, Dict[str, float]],
    output_dir: str | Path,
) -> Path:
    """Write a one-page markdown scouting report and opening_book_bias.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    bias_path = out / "opening_book_bias.json"
    with open(bias_path, "w", encoding="utf-8") as f:
        json.dump(book_biases, f, indent=2)

    report_path = out / "opponent_report.md"
    phases = summary["blunders_by_phase"]  # type: ignore[index]
    eg = summary["endgame"]  # type: ignore[index]
    tt = summary["time_trouble"]  # type: ignore[index]

    lines = [
        f"# Opponent Prep Report: `{summary['username']}`",
        "",
        f"- **Games Analyzed**: {summary['games_analyzed']}",
        f"- **Moves Evaluated**: {summary['moves_checked']}",
        f"- **Overall Blunder Rate (>200 cp)**: {float(summary['blunder_rate']) * 100:.2f}%",  # type: ignore[arg-type]
        f"- **Blunders by Phase**: Opening={phases['opening']}, "  # type: ignore[index]
        f"Middlegame={phases['middlegame']}, Endgame={phases['endgame']}",  # type: ignore[index]
        f"- **Endgame Score**: {eg['score']} across {eg['games_reaching_endgame']} endgames",  # type: ignore[index]
        f"- **Time Trouble (<30s)**: {float(tt['low_time_blunder_rate']) * 100:.2f}% blunder rate "  # type: ignore[index,arg-type]
        f"(vs {float(tt['normal_time_blunder_rate']) * 100:.2f}% with >=30s)",  # type: ignore[index,arg-type]
        "",
        "## Worst Openings as White (Target These as Black)",
    ]
    for item in summary["worst_openings_as_white"]:  # type: ignore[attr-defined]
        lines.append(
            f"- `{item['line']}` — {item['games']} games ({item['w_d_l']}), score={item['score']}"
        )

    lines.append("")
    lines.append("## Worst Openings as Black (Target These as White)")
    for item in summary["worst_openings_as_black"]:  # type: ignore[attr-defined]
        lines.append(
            f"- `{item['line']}` — {item['games']} games ({item['w_d_l']}), score={item['score']}"
        )

    lines.append("")
    lines.append(
        f"Opening-book bias targets saved to `{bias_path}` "
        f"({len(book_biases)} positions)."
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze opponent Chess.com/Lichess games.")
    parser.add_argument("--config", default="src/config.yaml")
    parser.add_argument("--platform", choices=["chesscom", "lichess"], required=True)
    parser.add_argument("--username", required=True)
    parser.add_argument("--max-games", type=int, default=100)
    parser.add_argument("--no-stockfish", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    opp_cfg = cfg.get("opponent", {})
    ua = opp_cfg.get("user_agent", "ChessAI-OpponentPrep/1.0")
    out_dir = Path(cfg.get("paths", {}).get("data_opponent", "data/opponent"))

    if args.platform == "chesscom":
        games = fetch_chesscom_games(args.username, user_agent=ua)
    else:
        games = fetch_lichess_games(
            args.username, user_agent=ua, max_games=args.max_games
        )

    sf_path = (
        None
        if args.no_stockfish
        else find_stockfish_binary(cfg.get("stockfish", {}).get("path"))
    )

    summary, biases = analyze_games(
        games=games,
        target_username=args.username,
        stockfish_path=sf_path,
        blunder_threshold_cp=int(opp_cfg.get("blunder_threshold_cp", 200)),
        max_opening_moves=int(opp_cfg.get("max_opening_moves", 8)),
        max_analyzed_games=args.max_games,
    )
    report_path = write_opponent_report(summary, biases, out_dir)
    print(f"Opponent report written to: {report_path}")


if __name__ == "__main__":
    main()

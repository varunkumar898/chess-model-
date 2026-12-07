"""Streaming chess PGN data pipeline.

Streams .pgn.zst (and .pgn / .zip) files without full decompression, filters
high-rated standard games, encodes positions as 8x8x18 tensors with UCI move
indices, splits by GAME (98/1/1) to prevent leakage, and writes sharded .npz
files (~500k positions per shard) to local disk or Google Drive.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import chess
import chess.pgn
import numpy as np
import requests
import yaml
import zstandard as zstd
from tqdm import tqdm

from src.encoding import VOCAB_SIZE, board_to_tensor, move_to_index

VALID_RESULTS = {"1-0", "0-1", "1/2-1/2"}
ABNORMAL_TERMINATIONS = {
    "time forfeit",
    "abandoned",
    "rules infraction",
    "unterminated",
}


@dataclass
class PipelineConfig:
    """Configuration for streaming PGN processing and sharding."""

    min_elo: int = 2200
    min_time_control_seconds: int = 180  # 3+0 minimum (no bullet)
    min_moves: int = 10  # 10 full moves = 20 plies
    require_normal_termination: bool = True
    allow_missing_time_control: bool = False
    skip_opening_plies_prob: float = 0.25
    max_skip_plies: int = 5
    shard_size: int = 500_000
    split_ratios: Tuple[float, float, float] = (0.98, 0.01, 0.01)
    max_positions: Optional[int] = None
    compress_shards: bool = True
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path, tiny: bool = False) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        d = raw.get("data", {})
        ratios = d.get("split_ratios", {})
        split_tuple = (
            float(ratios.get("train", 0.98)),
            float(ratios.get("val", 0.01)),
            float(ratios.get("test", 0.01)),
        )
        max_pos = (
            int(d.get("tiny_set_positions", 1_000_000))
            if tiny
            else d.get("full_set_positions")
        )
        return cls(
            min_elo=int(d.get("min_elo", 2200)),
            min_time_control_seconds=int(d.get("min_time_control_seconds", 180)),
            min_moves=int(d.get("min_moves", 10)),
            require_normal_termination=bool(d.get("require_normal_termination", True)),
            skip_opening_plies_prob=float(d.get("skip_opening_plies_prob", 0.25)),
            max_skip_plies=int(d.get("max_skip_plies", 5)),
            shard_size=int(d.get("shard_size", 500_000)),
            split_ratios=split_tuple,
            max_positions=int(max_pos) if max_pos is not None else None,
            seed=int(raw.get("training", {}).get("seed", 42)),
        )


def parse_elo(value: Optional[str]) -> Optional[int]:
    """Parse an Elo header string, returning None if missing or invalid."""
    if not value:
        return None
    try:
        return int(value.strip())
    except ValueError:
        return None


def parse_time_control_base(tc: Optional[str]) -> Optional[int]:
    """Return base time in seconds from a PGN TimeControl header (e.g. '180+0')."""
    if not tc:
        return None
    tc = tc.strip()
    if tc in {"-", "?", "*"} or tc.startswith("1/"):
        return None
    # Handle multi-stage time controls like '40/5400+30:1800+30' -> take first stage
    first_stage = tc.split(":")[0]
    if "/" in first_stage:
        first_stage = first_stage.split("/")[-1]
    base_str = first_stage.split("+")[0]
    try:
        return int(base_str)
    except ValueError:
        return None


def is_valid_game_headers(
    headers: chess.pgn.Headers, cfg: PipelineConfig
) -> bool:
    """Check Elo, termination, result, variant, and time control headers."""
    variant = headers.get("Variant", "Standard").strip().lower()
    if variant not in {"standard", ""}:
        return False

    result = headers.get("Result", "").strip()
    if result not in VALID_RESULTS:
        return False

    white_elo = parse_elo(headers.get("WhiteElo"))
    black_elo = parse_elo(headers.get("BlackElo"))
    if white_elo is None or black_elo is None:
        return False
    if white_elo < cfg.min_elo or black_elo < cfg.min_elo:
        return False

    if cfg.require_normal_termination:
        term = headers.get("Termination", "Normal").strip().lower()
        if term in ABNORMAL_TERMINATIONS:
            return False

    tc_raw = headers.get("TimeControl")
    base_sec = parse_time_control_base(tc_raw)
    if base_sec is None:
        if not cfg.allow_missing_time_control:
            return False
    elif base_sec < cfg.min_time_control_seconds:
        return False

    return True


def assign_game_split(
    rng: random.Random, split_ratios: Tuple[float, float, float]
) -> str:
    """Assign a whole game to 'train', 'val', or 'test'."""
    train_r, val_r, _ = split_ratios
    r = rng.random()
    if r < train_r:
        return "train"
    if r < train_r + val_r:
        return "val"
    return "test"


@contextmanager
def open_pgn_stream(path_or_url: str | Path) -> Iterator[io.TextIOBase]:
    """Stream-open a .pgn, .pgn.zst, or .zip from local disk or HTTP(S) URL."""
    raw_str = str(path_or_url)
    if raw_str.startswith(("http://", "https://")):
        headers = {"User-Agent": "ChessAI-DataPipeline/1.0"}
        with requests.get(raw_str, stream=True, headers=headers, timeout=60) as resp:
            resp.raise_for_status()
            resp.raw.decode_content = True
            if raw_str.lower().endswith(".zst"):
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(resp.raw) as reader:
                    text_stream = io.TextIOWrapper(
                        reader, encoding="utf-8", errors="replace"
                    )
                    try:
                        yield text_stream
                    finally:
                        text_stream.detach()
            else:
                text_stream = io.TextIOWrapper(
                    resp.raw, encoding="utf-8", errors="replace"
                )
                try:
                    yield text_stream
                finally:
                    text_stream.detach()
        return

    path = Path(path_or_url)
    suffix = path.suffix.lower()

    if suffix == ".zst":
        dctx = zstd.ZstdDecompressor()
        with open(path, "rb") as raw_f:
            with dctx.stream_reader(raw_f) as reader:
                text_stream = io.TextIOWrapper(
                    reader, encoding="utf-8", errors="replace"
                )
                try:
                    yield text_stream
                finally:
                    text_stream.detach()
    elif suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            pgn_names = [n for n in zf.namelist() if n.lower().endswith(".pgn")]
            if not pgn_names:
                raise ValueError(f"No .pgn file found inside archive: {path}")
            with zf.open(pgn_names[0], "r") as member:
                text_stream = io.TextIOWrapper(
                    member, encoding="utf-8", errors="replace"
                )
                try:
                    yield text_stream
                finally:
                    text_stream.detach()
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            yield f


def extract_game_positions(
    game: chess.pgn.Game,
    cfg: PipelineConfig,
    rng: random.Random,
) -> Optional[Tuple[List[np.ndarray], List[int]]]:
    """Extract (board_tensor, move_idx) pairs from a single validated game.

    Returns None if the game has fewer than cfg.min_moves full moves.
    """
    moves = list(game.mainline_moves())
    if len(moves) < cfg.min_moves * 2:
        return None

    skip_plies = 0
    if cfg.skip_opening_plies_prob > 0 and rng.random() < cfg.skip_opening_plies_prob:
        max_skip = min(cfg.max_skip_plies, len(moves) - 1)
        if max_skip >= 1:
            skip_plies = rng.randint(1, max_skip)

    board = game.board()
    boards: List[np.ndarray] = []
    move_indices: List[int] = []

    for ply_idx, move in enumerate(moves):
        if ply_idx >= skip_plies:
            try:
                m_idx = move_to_index(move)
            except ValueError:
                board.push(move)
                continue
            boards.append(board_to_tensor(board))
            move_indices.append(m_idx)
        board.push(move)

    if not boards:
        return None
    return boards, move_indices


@dataclass
class _SplitBuffer:
    name: str
    output_dir: Path
    shard_size: int
    compress: bool
    boards: List[np.ndarray] = field(default_factory=list)
    moves: List[np.ndarray] = field(default_factory=list)
    buffered_count: int = 0
    total_positions: int = 0
    total_games: int = 0
    shards: List[str] = field(default_factory=list)

    def add(self, game_boards: List[np.ndarray], game_moves: List[int]) -> None:
        b_arr = np.stack(game_boards, axis=0).astype(np.uint8)
        m_arr = np.asarray(game_moves, dtype=np.int32)
        self.boards.append(b_arr)
        self.moves.append(m_arr)
        self.buffered_count += len(m_arr)
        self.total_positions += len(m_arr)
        self.total_games += 1

        while self.buffered_count >= self.shard_size:
            self._flush(limit=self.shard_size)

    def _flush(self, limit: Optional[int] = None) -> None:
        if self.buffered_count == 0:
            return
        all_b = np.concatenate(self.boards, axis=0)
        all_m = np.concatenate(self.moves, axis=0)

        if limit is not None and len(all_m) > limit:
            save_b, rem_b = all_b[:limit], all_b[limit:]
            save_m, rem_m = all_m[:limit], all_m[limit:]
            self.boards = [rem_b]
            self.moves = [rem_m]
            self.buffered_count = len(rem_m)
        else:
            save_b, save_m = all_b, all_m
            self.boards = []
            self.moves = []
            self.buffered_count = 0

        split_dir = self.output_dir / self.name
        split_dir.mkdir(parents=True, exist_ok=True)
        shard_idx = len(self.shards)
        shard_path = split_dir / f"shard_{shard_idx:05d}.npz"
        save_fn = np.savez_compressed if self.compress else np.savez
        save_fn(shard_path, boards=save_b, moves=save_m)
        self.shards.append(str(shard_path.relative_to(self.output_dir)))

    def finalize(self) -> None:
        self._flush(limit=None)


def process_pgn_files(
    input_paths: List[str | Path],
    output_dir: str | Path,
    cfg: PipelineConfig,
    show_progress: bool = True,
) -> Dict[str, object]:
    """Stream-process PGN/.pgn.zst/.zip files into sharded train/val/test sets."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg.seed)

    buffers: Dict[str, _SplitBuffer] = {
        split: _SplitBuffer(
            name=split,
            output_dir=out_path,
            shard_size=cfg.shard_size,
            compress=cfg.compress_shards,
        )
        for split in ("train", "val", "test")
    }

    games_seen = 0
    games_kept = 0
    total_positions = 0
    stop_early = False

    pbar = tqdm(desc="Positions encoded", unit="pos", disable=not show_progress)

    for src_path in input_paths:
        if stop_early:
            break
        with open_pgn_stream(src_path) as stream:
            while True:
                game = chess.pgn.read_game(stream)
                if game is None:
                    break
                games_seen += 1

                if not is_valid_game_headers(game.headers, cfg):
                    continue

                extracted = extract_game_positions(game, cfg, rng)
                if extracted is None:
                    continue

                game_boards, game_moves = extracted
                split = assign_game_split(rng, cfg.split_ratios)
                buffers[split].add(game_boards, game_moves)

                games_kept += 1
                added = len(game_moves)
                total_positions += added
                pbar.update(added)

                if cfg.max_positions is not None and total_positions >= cfg.max_positions:
                    stop_early = True
                    break

    pbar.close()

    for buf in buffers.values():
        buf.finalize()

    manifest: Dict[str, object] = {
        "vocab_size": VOCAB_SIZE,
        "games_seen": games_seen,
        "games_kept": games_kept,
        "total_positions": total_positions,
        "shard_size": cfg.shard_size,
        "splits": {
            name: {
                "games": buf.total_games,
                "positions": buf.total_positions,
                "shards": buf.shards,
            }
            for name, buf in buffers.items()
        },
    }

    manifest_path = out_path / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def download_file(url: str, dest_path: str | Path, chunk_size: int = 1 << 20) -> Path:
    """Stream-download a PGN/archive file (Lichess Elite, Lichess monthly, TWIC)."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "ChessAI-DataPipeline/1.0"}
    with requests.get(url, stream=True, headers=headers, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-process chess PGNs into shards.")
    parser.add_argument(
        "--input", nargs="+", required=True, help="Input .pgn, .pgn.zst, or .zip files."
    )
    parser.add_argument(
        "--output", required=True, help="Output directory for sharded .npz files."
    )
    parser.add_argument(
        "--config", default="src/config.yaml", help="Path to config.yaml."
    )
    parser.add_argument(
        "--tiny", action="store_true", help="Cap at tiny_set_positions (1M positions)."
    )
    parser.add_argument(
        "--max-positions", type=int, default=None, help="Override max positions."
    )
    parser.add_argument(
        "--allow-missing-tc",
        action="store_true",
        help="Allow games without TimeControl header (e.g. TWIC OTB games).",
    )
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config, tiny=args.tiny)
    if args.max_positions is not None:
        cfg.max_positions = args.max_positions
    if args.allow_missing_tc:
        cfg.allow_missing_time_control = True

    manifest = process_pgn_files(args.input, args.output, cfg)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

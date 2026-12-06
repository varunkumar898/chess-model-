"""Unit tests for board/move encoding and streaming PGN data pipeline."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List

import chess
import chess.pgn
import numpy as np
import pytest
import zstandard as zstd

from src.data_pipeline import (
    PipelineConfig,
    parse_time_control_base,
    process_pgn_files,
)
from src.encoding import (
    VOCAB_SIZE,
    board_to_tensor,
    index_to_move,
    legal_move_mask,
    move_to_index,
    tensor_to_board,
)


def _make_pgn_text(
    white_elo: int,
    black_elo: int,
    tc: str,
    termination: str,
    moves_san: List[str],
    result: str = "1-0",
    event: str = "Test",
) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = event
    game.headers["White"] = "PlayerW"
    game.headers["Black"] = "PlayerB"
    game.headers["WhiteElo"] = str(white_elo)
    game.headers["BlackElo"] = str(black_elo)
    game.headers["TimeControl"] = tc
    game.headers["Termination"] = termination
    game.headers["Result"] = result

    node = game
    board = game.board()
    for san in moves_san:
        move = board.parse_san(san)
        node = node.add_variation(move)
        board.push(move)

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter)


def _write_zst_pgn(path: Path, pgn_texts: List[str]) -> None:
    joined = "\n\n".join(pgn_texts) + "\n"
    cctx = zstd.ZstdCompressor()
    with open(path, "wb") as f:
        with cctx.stream_writer(f) as writer:
            writer.write(joined.encode("utf-8"))


def test_encoding_round_trip() -> None:
    fens = [
        chess.STARTING_FEN,
        # Mid-game with partial castling rights and en passant square
        "r1bqkbnr/ppp1pppp/2n5/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        # Black to move, no castling rights
        "r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R b - - 4 8",
    ]
    for fen in fens:
        board = chess.Board(fen)
        tensor = board_to_tensor(board)
        assert tensor.shape == (8, 8, 18)
        assert tensor.dtype == np.uint8

        reconstructed = tensor_to_board(tensor)
        assert reconstructed.board_fen() == board.board_fen()
        assert reconstructed.turn == board.turn
        assert reconstructed.castling_rights == board.castling_rights
        assert reconstructed.ep_square == board.ep_square


def test_move_vocab_and_illegal_move_masking() -> None:
    assert VOCAB_SIZE == 1968

    # Starting position: 20 legal moves
    board = chess.Board()
    mask = legal_move_mask(board)
    assert mask.shape == (VOCAB_SIZE,)
    assert mask.dtype == bool
    assert int(mask.sum()) == 20

    # Illegal move must be masked out
    assert not mask[move_to_index("e1e8")]
    assert mask[move_to_index("e2e4")]
    assert index_to_move(move_to_index("e2e4")) == "e2e4"

    # Promotion position: White pawn on e7 can promote to q, r, b, n
    promo_board = chess.Board("k7/4P3/8/8/8/8/8/4K3 w - - 0 1")
    promo_mask = legal_move_mask(promo_board)
    for suffix in ("q", "r", "b", "n"):
        idx = move_to_index(f"e7e8{suffix}")
        assert promo_mask[idx]
    # Non-promotion e7e8 is NOT legal for a pawn
    assert not promo_mask[move_to_index("e7e8")]


def test_parse_time_control_base() -> None:
    assert parse_time_control_base("180+0") == 180
    assert parse_time_control_base("300+3") == 300
    assert parse_time_control_base("60+0") == 60
    assert parse_time_control_base("40/5400+30:1800+30") == 5400
    assert parse_time_control_base("-") is None
    assert parse_time_control_base(None) is None


def test_streaming_zst_filtering_and_sharding(tmp_path: Path) -> None:
    # 12 full moves (24 plies) valid game
    valid_moves = [
        "e4", "e5", "Nf3", "Nc6", "Bb5", "a6",
        "Ba4", "Nf6", "O-O", "Be7", "Re1", "b5",
        "Bb3", "d6", "c3", "O-O", "h3", "Nb8",
        "d4", "Nbd7", "Nbd2", "Bb7", "Bc2", "Re8",
    ]
    short_moves = ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"]

    pgns = [
        # 1. Valid: 2400 vs 2250, 300+0, Normal, 12 moves
        _make_pgn_text(2400, 2250, "300+0", "Normal", valid_moves),
        # 2. Invalid Elo (< 2200)
        _make_pgn_text(2199, 2400, "300+0", "Normal", valid_moves),
        # 3. Invalid bullet TC (< 180s)
        _make_pgn_text(2400, 2400, "60+0", "Normal", valid_moves),
        # 4. Invalid short game (< 10 moves)
        _make_pgn_text(2400, 2400, "300+0", "Normal", short_moves),
        # 5. Invalid termination
        _make_pgn_text(2400, 2400, "300+0", "Time forfeit", valid_moves),
    ]

    zst_path = tmp_path / "sample.pgn.zst"
    _write_zst_pgn(zst_path, pgns)

    out_dir = tmp_path / "processed"
    cfg = PipelineConfig(
        min_elo=2200,
        min_time_control_seconds=180,
        min_moves=10,
        skip_opening_plies_prob=0.0,
        shard_size=10,  # Force multiple shards from 24 positions
        split_ratios=(1.0, 0.0, 0.0),
        seed=42,
    )

    manifest = process_pgn_files([zst_path], out_dir, cfg, show_progress=False)

    assert manifest["games_seen"] == 5
    assert manifest["games_kept"] == 1
    assert manifest["total_positions"] == 24
    assert len(manifest["splits"]["train"]["shards"]) == 3  # 10 + 10 + 4

    # Ensure no unzipped .pgn file was created
    assert not any(tmp_path.glob("*.pgn"))

    # Verify shard contents
    shard0 = np.load(out_dir / manifest["splits"]["train"]["shards"][0])
    assert shard0["boards"].shape == (10, 8, 8, 18)
    assert shard0["moves"].shape == (10,)


def test_no_game_level_leakage_across_splits(tmp_path: Path) -> None:
    # Create 20 distinct games with unique first moves/positions after move 1
    openings = [
        ["e4", "e5"], ["d4", "d5"], ["c4", "e5"], ["Nf3", "d5"],
        ["g3", "d5"], ["b3", "e5"], ["f4", "d5"], ["Nc3", "d5"],
        ["e4", "c5"], ["d4", "Nf6"], ["c4", "c5"], ["Nf3", "Nf6"],
        ["e4", "e6"], ["d4", "e6"], ["e4", "c6"], ["d4", "c6"],
        ["e4", "d6"], ["d4", "g6"], ["c4", "g6"], ["Nf3", "c5"],
    ]
    tail = [
        "a3", "a6", "h3", "h6", "a4", "a5", "h4", "h5",
        "b3", "b6", "g3", "g6", "b4", "b5", "f3", "f6",
        "c3", "c6", "d3", "d6",
    ]

    pgns = []
    for i, op in enumerate(openings):
        b = chess.Board()
        seq = list(op)
        for s in seq:
            b.push(b.parse_san(s))
        # Append 20 deterministic legal moves so every game has >= 10 full moves
        for _ in range(20):
            m = next(iter(b.legal_moves))
            seq.append(b.san(m))
            b.push(m)
        pgns.append(_make_pgn_text(2400, 2400, "300+0", "Normal", seq, event=f"G{i}"))

    zst_path = tmp_path / "leakage_test.pgn.zst"
    _write_zst_pgn(zst_path, pgns)

    out_dir = tmp_path / "processed_split"
    cfg = PipelineConfig(
        min_elo=2200,
        min_time_control_seconds=180,
        min_moves=10,
        skip_opening_plies_prob=0.0,
        shard_size=1000,
        split_ratios=(0.6, 0.2, 0.2),
        seed=123,
    )

    manifest = process_pgn_files([zst_path], out_dir, cfg, show_progress=False)

    # Every kept game has 22 positions (2 + 20 plies), so each split's position count
    # MUST be an exact multiple of 22 (and match games * 22).
    for split_name in ("train", "val", "test"):
        split_info = manifest["splits"][split_name]
        assert split_info["positions"] == split_info["games"] * 22

    # Furthermore, the initial board (starting position) appears once per game;
    # total starting positions across all splits == games_kept.
    start_tensor = board_to_tensor(chess.Board())
    total_start_positions = 0
    for split_name in ("train", "val", "test"):
        for shard_rel in manifest["splits"][split_name]["shards"]:
            data = np.load(out_dir / shard_rel)
            matches = np.all(data["boards"] == start_tensor, axis=(1, 2, 3))
            total_start_positions += int(np.sum(matches))
    assert total_start_positions == manifest["games_kept"]

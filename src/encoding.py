"""Board tensor (8x8x18) and fixed UCI move vocabulary encoding.

Board tensor layout (shape: (8, 8, 18), dtype: uint8):
  - Planes 0..5:   White pieces (P, N, B, R, Q, K)
  - Planes 6..11:  Black pieces (p, n, b, r, q, k)
  - Plane 12:      Side to move (all 1s if White to move, else 0s)
  - Planes 13..16: Castling rights (WK, WQ, BK, BQ; all 1s if available)
  - Plane 17:      En passant target square (1 at target square, else 0)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import chess
import numpy as np

NUM_PLANES = 18
BOARD_SIZE = 8

# Piece type order: PAWN=1 .. KING=6 -> indices 0..5 (White), 6..11 (Black)
_PIECE_TYPES: Tuple[chess.PieceType, ...] = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)


def _build_move_vocab() -> Tuple[List[str], Dict[str, int]]:
    """Build deterministic UCI move vocabulary covering all legal chess moves.

    Includes:
      - All queen-ray (orthogonal + diagonal) and knight moves between distinct squares.
      - All pawn promotion moves (q, r, b, n) on ranks 7->8 (White) and 2->1 (Black).
    Total vocabulary size: 1968 moves.
    """
    moves: List[str] = []

    for from_sq in range(64):
        from_rank = chess.square_rank(from_sq)
        from_file = chess.square_file(from_sq)
        from_name = chess.square_name(from_sq)

        for to_sq in range(64):
            if from_sq == to_sq:
                continue
            to_rank = chess.square_rank(to_sq)
            to_file = chess.square_file(to_sq)
            dr = to_rank - from_rank
            df = to_file - from_file

            is_queen_move = (dr == 0) or (df == 0) or (abs(dr) == abs(df))
            is_knight_move = (abs(dr), abs(df)) in ((1, 2), (2, 1))

            if not (is_queen_move or is_knight_move):
                continue

            to_name = chess.square_name(to_sq)
            moves.append(f"{from_name}{to_name}")

            # Pawn promotions: rank 6->7 (White) or rank 1->0 (Black) with |df| <= 1
            is_white_promo = (from_rank == 6 and to_rank == 7 and abs(df) <= 1)
            is_black_promo = (from_rank == 1 and to_rank == 0 and abs(df) <= 1)
            if is_white_promo or is_black_promo:
                for promo in ("q", "r", "b", "n"):
                    moves.append(f"{from_name}{to_name}{promo}")

    move_to_idx = {m: i for i, m in enumerate(moves)}
    return moves, move_to_idx


IDX_TO_MOVE: List[str] = []
MOVE_TO_IDX: Dict[str, int] = {}
IDX_TO_MOVE, MOVE_TO_IDX = _build_move_vocab()
VOCAB_SIZE: int = len(IDX_TO_MOVE)


def move_to_index(move: chess.Move | str) -> int:
    """Convert a chess.Move or UCI string to its vocabulary index."""
    uci = move.uci() if isinstance(move, chess.Move) else str(move)
    if uci not in MOVE_TO_IDX:
        raise ValueError(f"Move '{uci}' is not in the UCI move vocabulary.")
    return MOVE_TO_IDX[uci]


def index_to_move(idx: int) -> str:
    """Convert a vocabulary index back to its UCI move string."""
    if not (0 <= idx < VOCAB_SIZE):
        raise IndexError(f"Move index {idx} out of range [0, {VOCAB_SIZE}).")
    return IDX_TO_MOVE[idx]


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """Return a boolean mask of shape (VOCAB_SIZE,) with True for legal moves."""
    mask = np.zeros(VOCAB_SIZE, dtype=bool)
    for move in board.legal_moves:
        uci = move.uci()
        idx = MOVE_TO_IDX.get(uci)
        if idx is not None:
            mask[idx] = True
    return mask


def board_to_tensor(board: chess.Board) -> np.ndarray:
    """Encode a python-chess Board as an (8, 8, 18) uint8 numpy array."""
    tensor = np.zeros((BOARD_SIZE, BOARD_SIZE, NUM_PLANES), dtype=np.uint8)

    for color_offset, color in ((0, chess.WHITE), (6, chess.BLACK)):
        for type_idx, piece_type in enumerate(_PIECE_TYPES):
            plane_idx = color_offset + type_idx
            for sq in board.pieces(piece_type, color):
                rank = chess.square_rank(sq)
                file = chess.square_file(sq)
                tensor[rank, file, plane_idx] = 1

    if board.turn == chess.WHITE:
        tensor[:, :, 12] = 1

    if board.has_kingside_castling_rights(chess.WHITE):
        tensor[:, :, 13] = 1
    if board.has_queenside_castling_rights(chess.WHITE):
        tensor[:, :, 14] = 1
    if board.has_kingside_castling_rights(chess.BLACK):
        tensor[:, :, 15] = 1
    if board.has_queenside_castling_rights(chess.BLACK):
        tensor[:, :, 16] = 1

    if board.ep_square is not None:
        ep_rank = chess.square_rank(board.ep_square)
        ep_file = chess.square_file(board.ep_square)
        tensor[ep_rank, ep_file, 17] = 1

    return tensor


def tensor_to_board(tensor: np.ndarray) -> chess.Board:
    """Reconstruct a python-chess Board from an (8, 8, 18) uint8 tensor.

    Restores piece placement, side to move, castling rights, and en passant square.
    """
    if tensor.shape != (BOARD_SIZE, BOARD_SIZE, NUM_PLANES):
        raise ValueError(
            f"Expected shape {(BOARD_SIZE, BOARD_SIZE, NUM_PLANES)}, got {tensor.shape}"
        )

    board = chess.Board.empty()

    for color_offset, color in ((0, chess.WHITE), (6, chess.BLACK)):
        for type_idx, piece_type in enumerate(_PIECE_TYPES):
            plane = tensor[:, :, color_offset + type_idx]
            ranks, files = np.where(plane > 0)
            for rank, file in zip(ranks, files):
                sq = chess.square(int(file), int(rank))
                board.set_piece_at(sq, chess.Piece(piece_type, color))

    board.turn = chess.WHITE if np.any(tensor[:, :, 12] > 0) else chess.BLACK

    castling_fen = ""
    if np.any(tensor[:, :, 13] > 0):
        castling_fen += "K"
    if np.any(tensor[:, :, 14] > 0):
        castling_fen += "Q"
    if np.any(tensor[:, :, 15] > 0):
        castling_fen += "k"
    if np.any(tensor[:, :, 16] > 0):
        castling_fen += "q"
    board.set_castling_fen(castling_fen or "-")

    ep_coords = np.argwhere(tensor[:, :, 17] > 0)
    if len(ep_coords) == 1:
        ep_rank, ep_file = int(ep_coords[0][0]), int(ep_coords[0][1])
        board.ep_square = chess.square(ep_file, ep_rank)
    else:
        board.ep_square = None

    return board

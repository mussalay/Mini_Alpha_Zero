
import chess
import numpy as np


def encode_board(board: chess.Board) -> np.ndarray:

    tensor = np.zeros((18, 8, 8), dtype=np.uint8)

    # Channels 0-11: pieces
    for square, piece in board.piece_map().items():

        channel = piece.piece_type - 1

        if piece.color == chess.BLACK:
            channel += 6

        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)

        tensor[channel, row, col] = 1

    # Channel 12: side to move
    tensor[12, :, :] = int(board.turn)

    # Channels 13-16: castling rights
    tensor[13, :, :] = int(
        board.has_kingside_castling_rights(chess.WHITE)
    )

    tensor[14, :, :] = int(
        board.has_queenside_castling_rights(chess.WHITE)
    )

    tensor[15, :, :] = int(
        board.has_kingside_castling_rights(chess.BLACK)
    )

    tensor[16, :, :] = int(
        board.has_queenside_castling_rights(chess.BLACK)
    )

    # Channel 17: en passant
    if board.ep_square is not None:

        row = 7 - chess.square_rank(board.ep_square)
        col = chess.square_file(board.ep_square)

        tensor[17, row, col] = 1

    return tensor


def encode_fen(fen: str) -> np.ndarray:

    board = chess.Board(fen)

    return encode_board(board)

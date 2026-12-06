
import chess


def generate_move_vocabulary():

    moves = set()

    for from_square in chess.SQUARES:

        for to_square in chess.SQUARES:

            if from_square == to_square:
                continue

            file_diff = abs(
                chess.square_file(from_square)
                - chess.square_file(to_square)
            )

            rank_diff = abs(
                chess.square_rank(from_square)
                - chess.square_rank(to_square)
            )

            # Straight, diagonal and knight moves
            if (
                file_diff == 0
                or rank_diff == 0
                or file_diff == rank_diff
                or (file_diff, rank_diff) in [(1, 2), (2, 1)]
            ):

                move = chess.Move(from_square, to_square)

                moves.add(move.uci())

            # Pawn promotions
            from_rank = chess.square_rank(from_square)
            to_rank = chess.square_rank(to_square)

            if (
                (from_rank, to_rank) in [(6, 7), (1, 0)]
                and file_diff <= 1
            ):

                for promotion in [
                    chess.QUEEN,
                    chess.ROOK,
                    chess.BISHOP,
                    chess.KNIGHT
                ]:

                    move = chess.Move(
                        from_square,
                        to_square,
                        promotion=promotion
                    )

                    moves.add(move.uci())

    return sorted(moves)

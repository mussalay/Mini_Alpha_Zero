
import pygame
import chess
import chess.pgn
import time

from engine.inference import ChessEngine
from engine.mcts import MCTS

pygame.init()

SIZE = 72
BOARD_SIZE = SIZE * 8
WIDTH = BOARD_SIZE + 300
HEIGHT = BOARD_SIZE

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Mini AlphaZero")

clock = pygame.time.Clock()

piece_font = pygame.font.SysFont("Segoe UI Symbol", 58)
font = pygame.font.SysFont("Arial", 18)
title_font = pygame.font.SysFont("Arial", 25, bold=True)

LIGHT = (238, 238, 210)
DARK = (118, 150, 86)
BG = (32, 34, 37)
WHITE = (240, 240, 240)
GREEN = (163, 230, 53)

PIECES = {
    "K": "♔", "Q": "♕", "R": "♖",
    "B": "♗", "N": "♘", "P": "♙",
    "k": "♚", "q": "♛", "r": "♜",
    "b": "♝", "n": "♞", "p": "♟"
}

board = chess.Board()

engines = {
    "MLP": ChessEngine("mlp"),
    "ResNet": ChessEngine("resnet")
}

mode = "ResNet + MCTS"
simulations = 64
human_color = chess.WHITE

selected = None
last_move = None
think_time = 0.0
running = True


def text(value, x, y, color=WHITE, f=font):
    screen.blit(f.render(str(value), True, color), (x, y))


def square_xy(square):
    col = chess.square_file(square)
    row = 7 - chess.square_rank(square)

    if human_color == chess.BLACK:
        col, row = 7 - col, 7 - row

    return col * SIZE, row * SIZE


def mouse_square(pos):
    x, y = pos
    col, row = x // SIZE, y // SIZE

    if human_color == chess.BLACK:
        col, row = 7 - col, 7 - row

    return chess.square(col, 7 - row)


def draw_board():
    for square in chess.SQUARES:
        x, y = square_xy(square)

        color = LIGHT if (
            chess.square_file(square)
            + chess.square_rank(square)
        ) % 2 else DARK

        if last_move and square in [
            last_move.from_square, last_move.to_square
        ]:
            color = (186, 202, 68)

        if square == selected:
            color = (246, 246, 105)

        pygame.draw.rect(
            screen, color, (x, y, SIZE, SIZE)
        )

        piece = board.piece_at(square)

        if piece:
            glyph = piece_font.render(
                PIECES[piece.symbol()], True, (20, 20, 20)
            )

            screen.blit(
                glyph,
                glyph.get_rect(
                    center=(x + SIZE // 2, y + SIZE // 2)
                )
            )

    if selected is not None:
        for move in board.legal_moves:
            if move.from_square == selected:
                x, y = square_xy(move.to_square)

                pygame.draw.circle(
                    screen, (65, 100, 55),
                    (x + SIZE // 2, y + SIZE // 2), 10
                )


def button(label, y):
    rect = pygame.Rect(BOARD_SIZE + 15, y, 270, 34)

    pygame.draw.rect(
        screen, (55, 59, 65), rect, border_radius=6
    )

    text(label, rect.x + 12, rect.y + 7)

    return rect


def get_engine():
    return engines["MLP" if mode == "MLP" else "ResNet"]


def draw_panel():
    x = BOARD_SIZE + 15

    pygame.draw.rect(
        screen, BG, (BOARD_SIZE, 0, 300, HEIGHT)
    )

    text("Mini AlphaZero", x, 15, GREEN, title_font)

    text(f"Engine: {mode}", x, 55)
    text(f"Simulations: {simulations}", x, 80)

    if board.is_game_over():
        status = f"Game over: {board.result()}"
    elif board.turn == human_color:
        status = "Your turn"
    else:
        status = "Engine thinking..."

    text(status, x, 110, GREEN)
    text(f"Think time: {think_time:.2f}s", x, 135)

    moves, value = get_engine().top_moves(board, 5)

    text(f"Evaluation: {value:+.3f}", x, 165)

    text("Top predicted moves:", x, 195, GREEN)

    for i, (move, probability) in enumerate(moves):
        text(
            f"{board.san(move)}: {probability:.1%}",
            x, 220 + i * 22
        )

    buttons = {
        "new": button("New Game", 340),
        "undo": button("Undo Move", 380),
        "model": button("Change Engine", 420),
        "color": button("Switch Color / New Game", 460),
        "save": button("Save PGN", 500)
    }

    return buttons


def reset_game():
    global board, selected, last_move, think_time

    board = chess.Board()
    selected = None
    last_move = None
    think_time = 0.0


def engine_move():
    global last_move, think_time

    start = time.perf_counter()
    engine = get_engine()

    if mode == "ResNet + MCTS":
        move, _ = MCTS(engine, simulations).search(board)
    else:
        move = engine.best_move(board)

    if move is not None:
        board.push(move)
        last_move = move

    think_time = time.perf_counter() - start


while running:
    screen.fill(BG)

    draw_board()
    buttons = draw_panel()

    pygame.display.flip()

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:
            pos = event.pos

            if buttons["new"].collidepoint(pos):
                reset_game()

            elif buttons["undo"].collidepoint(pos):
                for _ in range(2):
                    if board.move_stack:
                        board.pop()

                selected = None
                last_move = (
                    board.peek() if board.move_stack else None
                )

            elif buttons["model"].collidepoint(pos):
                modes = ["MLP", "ResNet", "ResNet + MCTS"]
                mode = modes[(modes.index(mode) + 1) % 3]

            elif buttons["color"].collidepoint(pos):
                human_color = not human_color
                reset_game()

            elif buttons["save"].collidepoint(pos):
                game = chess.pgn.Game.from_board(board)

                with open("game.pgn", "w", encoding="utf-8") as f:
                    print(game, file=f)

                print("Game saved to game.pgn")

            elif (
                pos[0] < BOARD_SIZE
                and board.turn == human_color
                and not board.is_game_over()
            ):
                square = mouse_square(pos)
                piece = board.piece_at(square)

                if piece and piece.color == human_color:
                    selected = square

                elif selected is not None:
                    move = chess.Move(selected, square)

                    if move not in board.legal_moves:
                        move = chess.Move(
                            selected, square,
                            promotion=chess.QUEEN
                        )

                    if move in board.legal_moves:
                        board.push(move)
                        last_move = move

                    selected = None

    if (
        running
        and board.turn != human_color
        and not board.is_game_over()
    ):
        draw_board()
        draw_panel()
        pygame.display.flip()

        engine_move()

    clock.tick(15)

pygame.quit()

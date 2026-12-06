
import json
import chess
import torch

from config import CHECKPOINT_DIR, PROCESSED_DIR, DEVICE
from engine.encoder import encode_board
from models.mlp import ChessMLP
from models.resnet import ChessResNet


class ChessEngine:

    def __init__(self, model_name="resnet", dataset_size=100000):
        self.device = torch.device(DEVICE)

        path = CHECKPOINT_DIR / f"{model_name}_{dataset_size}_best.pt"
        checkpoint = torch.load(path, map_location=self.device)

        if model_name == "mlp":
            self.model = ChessMLP()
        elif model_name == "resnet":
            self.model = ChessResNet(
                channels=checkpoint["resnet_channels"],
                blocks=checkpoint["residual_blocks"]
            )
        else:
            raise ValueError("Unknown model")

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        with open(PROCESSED_DIR / "move_vocabulary.json") as f:
            self.move_to_idx = json.load(f)

    @torch.inference_mode()
    def predict(self, board):
        if board.is_game_over():
            outcome = board.outcome()
            value = 0.0 if outcome.winner is None else (
                1.0 if outcome.winner == chess.WHITE else -1.0
            )
            return {}, value

        X = torch.tensor(
            encode_board(board),
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        policy, value = self.model(X)

        legal_moves = list(board.legal_moves)
        indices = [self.move_to_idx[m.uci()] for m in legal_moves]

        probabilities = torch.softmax(
            policy[0, indices], dim=0
        ).cpu().tolist()

        moves = dict(zip(legal_moves, probabilities))

        return moves, value.item()

    def best_move(self, board):
        moves, _ = self.predict(board)
        return max(moves, key=moves.get) if moves else None

    def top_moves(self, board, n=5):
        moves, value = self.predict(board)

        ranked = sorted(
            moves.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return ranked[:n], value


if __name__ == "__main__":
    board = chess.Board()

    for name in ["mlp", "resnet"]:
        engine = ChessEngine(name)
        moves, value = engine.top_moves(board)

        print(f"\nMODEL: {name.upper()}")
        print(f"Position evaluation: {value:.4f}")

        for move, probability in moves:
            print(f"{board.san(move)}: {probability:.2%}")

        print("Best move:", engine.best_move(board))

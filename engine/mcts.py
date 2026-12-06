
import math
import chess

from config import MCTS_SIMULATIONS, C_PUCT


class Node:

    def __init__(self, prior=1.0):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children = {}

    @property
    def value(self):
        return self.value_sum / self.visits if self.visits else 0.0

    def select(self):
        def score(item):
            _, child = item

            q = -child.value

            u = (
                C_PUCT * child.prior
                * math.sqrt(max(1, self.visits))
                / (1 + child.visits)
            )

            return q + u

        return max(self.children.items(), key=score)


class MCTS:

    def __init__(self, engine, simulations=MCTS_SIMULATIONS):
        self.engine = engine
        self.simulations = simulations

    def search(self, board):
        if board.is_game_over():
            return None, {}

        root = Node()

        for _ in range(self.simulations):
            position = board.copy()
            node = root
            path = [node]

            # Selection
            while node.children:
                move, node = node.select()
                position.push(move)
                path.append(node)

            # Expansion and evaluation
            moves, white_value = self.engine.predict(position)

            value = white_value if position.turn == chess.WHITE else -white_value

            if not position.is_game_over():
                node.children = {
                    move: Node(prior)
                    for move, prior in moves.items()
                }

            # Backpropagation
            for current in reversed(path):
                current.visits += 1
                current.value_sum += value
                value = -value

        visits = {
            move: child.visits
            for move, child in root.children.items()
        }

        best_move = max(
            root.children,
            key=lambda m: (
                root.children[m].visits,
                root.children[m].prior
            )
        )

        return best_move, visits


if __name__ == "__main__":
    from engine.inference import ChessEngine

    board = chess.Board()
    engine = ChessEngine("resnet")
    mcts = MCTS(engine, simulations=64)

    move, visits = mcts.search(board)

    print("MCTS best move:", board.san(move))

    for move, count in sorted(
        visits.items(),
        key=lambda item: item[1],
        reverse=True
    )[:5]:
        print(board.san(move), "Visits:", count)

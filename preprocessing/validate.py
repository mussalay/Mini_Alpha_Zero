import pandas as pd
import chess

from tqdm import tqdm
from config import RAW_DATASET_PATH, DATASET_SIZE


def validate_dataset():
    df = pd.read_csv(RAW_DATASET_PATH)

    print("\nDATASET INFORMATION")
    print("Shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicates:", df.duplicated().sum())
    print("Unique FEN:", df["fen"].nunique())

    print("\nSide distribution:")
    print(df["turn"].value_counts())

    print("\nEvaluation types:")
    print("CP:", df["cp"].notna().sum())
    print("Mate:", df["mate"].notna().sum())

    invalid_positions = 0
    invalid_moves = 0

    for row in tqdm(
        df.itertuples(index=False),
        total=len(df),
        desc="Validating"
    ):
        try:
            board = chess.Board(row.fen)

            if not board.is_valid():
                invalid_positions += 1
                continue

            move = chess.Move.from_uci(row.best_move)

            if move not in board.legal_moves:
                invalid_moves += 1

        except ValueError:
            invalid_positions += 1

    invalid_evaluations = (
        df["cp"].isna() == df["mate"].isna()
    ).sum()

    print("\nVALIDATION RESULTS")
    print("Invalid positions:", invalid_positions)
    print("Invalid moves:", invalid_moves)
    print("Invalid evaluations:", invalid_evaluations)

    assert len(df) == DATASET_SIZE
    assert invalid_positions == 0
    assert invalid_moves == 0
    assert invalid_evaluations == 0
    assert df["fen"].is_unique

    print("\nDataset validation passed!")


if __name__ == "__main__":
    validate_dataset()
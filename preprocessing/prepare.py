
import json

import numpy as np
import pandas as pd

from tqdm import tqdm
from sklearn.model_selection import train_test_split

from config import (
    RAW_DATASET_PATH,
    PROCESSED_DIR,
    RANDOM_SEED,
    VALUE_SCALE,
    NUM_MOVES,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
)

from engine.encoder import encode_fen
from engine.vocabulary import generate_move_vocabulary


def prepare_split(df, name, move_to_idx):

    size = len(df)

    X = np.lib.format.open_memmap(
        PROCESSED_DIR / f"X_{name}.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(size, 18, 8, 8)
    )

    y_policy = np.zeros(size, dtype=np.int64)
    y_value = np.zeros(size, dtype=np.float32)

    for i, row in enumerate(
        tqdm(
            df.itertuples(index=False),
            total=size,
            desc=f"Encoding {name}"
        )
    ):

        # Encode chess position
        X[i] = encode_fen(row.fen)

        # Encode best move
        y_policy[i] = move_to_idx[row.best_move]

        # Process missing CP values
        if pd.notna(row.cp):
            evaluation = float(row.cp)
        else:
            evaluation = np.sign(row.mate) * 20_000

        # Normalize evaluation
        y_value[i] = np.tanh(
            evaluation / VALUE_SCALE
        )

    X.flush()

    np.save(
        PROCESSED_DIR / f"y_policy_{name}.npy",
        y_policy
    )

    np.save(
        PROCESSED_DIR / f"y_value_{name}.npy",
        y_value
    )

    print(f"\n{name.upper()} RESULTS")
    print("X:", X.shape)
    print("Policy:", y_policy.shape)
    print("Value:", y_value.shape)
    print("Value min:", y_value.min())
    print("Value max:", y_value.max())

    del X


def main():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(RAW_DATASET_PATH)

    print("Dataset shape:", df.shape)

    # Generate move vocabulary
    vocabulary = generate_move_vocabulary()

    assert len(vocabulary) == NUM_MOVES

    move_to_idx = {
        move: idx
        for idx, move in enumerate(vocabulary)
    }

    with open(
        PROCESSED_DIR / "move_vocabulary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            move_to_idx,
            file,
            indent=4
        )

    print("Vocabulary size:", len(vocabulary))

    # Split dataset
    train_df, temp_df = train_test_split(
        df,
        train_size=TRAIN_RATIO,
        random_state=RANDOM_SEED
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED
    )

    print("\nDATASET SPLIT")
    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    # Save split positions for future evaluation
    for name, split in [
        ("train", train_df),
        ("val", val_df),
        ("test", test_df)
    ]:

        split.to_csv(
            PROCESSED_DIR / f"{name}_positions.csv",
            index=False
        )

        prepare_split(
            split,
            name,
            move_to_idx
        )

    print("\nPREPROCESSING COMPLETED")


if __name__ == "__main__":
    main()

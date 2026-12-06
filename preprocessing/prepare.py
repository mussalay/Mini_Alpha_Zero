import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from config import (RAW_DATASET_PATH, PROCESSED_DIR, DATASET_SIZE, RANDOM_SEED,
                    VALUE_SCALE, NUM_MOVES, TRAIN_RATIO, VAL_RATIO, TEST_RATIO)
from engine.encoder import encode_fen
from engine.vocabulary import generate_move_vocabulary
from preprocessing.download import clean_position


def prepare_split(df, name, move_to_idx):
    size = len(df)
    # Тензоры записываются на диск без загрузки всего массива в RAM.
    X = np.lib.format.open_memmap(
        PROCESSED_DIR / f"X_{name}.npy", mode="w+",
        dtype=np.uint8, shape=(size, 18, 8, 8))
    y_policy = np.zeros(size, dtype=np.int64)
    y_value = np.zeros(size, dtype=np.float32)
    for i, row in enumerate(tqdm(df.itertuples(index=False), total=size,
                                 desc=f"Encoding {name}")):
        X[i] = encode_fen(row.fen)
        y_policy[i] = move_to_idx[row.best_move]
        # Оценка с точки зрения белых; мат заменяется на ±20000 cp.
        evaluation = row.cp if pd.notna(row.cp) else np.sign(row.mate) * 20_000
        y_value[i] = np.tanh(evaluation / VALUE_SCALE)
    X.flush()
    np.save(PROCESSED_DIR / f"y_policy_{name}.npy", y_policy)
    np.save(PROCESSED_DIR / f"y_value_{name}.npy", y_value)
    print(f"{name}: X={X.shape}, policy={y_policy.shape}, value={y_value.shape}")
    del X


def main():
    start = time.perf_counter()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    vocabulary = generate_move_vocabulary()
    assert len(vocabulary) == NUM_MOVES
    move_to_idx = {move: idx for idx, move in enumerate(vocabulary)}

    # Очистка до разбиения исключает одинаковые позиции в разных выборках.
    chunks = []
    seen = set()
    rejected = duplicates = 0
    for chunk in pd.read_csv(RAW_DATASET_PATH, chunksize=50_000, keep_default_na=False):
        rows = []
        for row in chunk.to_dict("records"):
            row = clean_position(row)
            if row is None or row["best_move"] not in move_to_idx:
                rejected += 1
                continue
            key = " ".join(row["fen"].split()[:4])
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            rows.append(row)
            if len(seen) == DATASET_SIZE:
                break
        if rows:
            chunks.append(pd.DataFrame(rows))
        if len(seen) == DATASET_SIZE:
            break
    if len(seen) != DATASET_SIZE:
        raise RuntimeError(f"Need {DATASET_SIZE:,} clean positions, found {len(seen):,}")
    df = pd.concat(chunks, ignore_index=True)
    del chunks, seen

    # Сохраняем прежние seed и алгоритм случайного разбиения.
    train_df, remaining = train_test_split(
        df, train_size=int(DATASET_SIZE * TRAIN_RATIO), random_state=RANDOM_SEED)
    val_df, test_df = train_test_split(
        remaining, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED)
    with (PROCESSED_DIR / "move_vocabulary.json").open("w", encoding="utf-8") as file:
        json.dump(move_to_idx, file, indent=4)
    sizes = {}
    for name, split in [("train", train_df), ("val", val_df), ("test", test_df)]:
        sizes[name] = len(split)
        split.to_csv(PROCESSED_DIR / f"{name}_positions.csv", index=False)
        prepare_split(split, name, move_to_idx)
    summary = {"total": len(df), **sizes, "rejected": rejected,
               "duplicates": duplicates, "seconds": time.perf_counter() - start}
    with (PROCESSED_DIR / "preprocessing_summary.json").open("w") as file:
        json.dump(summary, file, indent=4)
    print(summary)


if __name__ == "__main__":
    main()

import csv
import io
import json
import math
import time

import chess
import requests
import zstandard as zstd
from tqdm import tqdm

from config import DATASET_URL, DATASET_SIZE, RAW_DATASET_PATH


# Проверяем и приводим к одному формату новые и уже загруженные записи.
def clean_position(row):
    try:
        board = chess.Board(row["fen"])
        move = board.parse_uci(row["best_move"])
        cp, mate = row.get("cp"), row.get("mate")
        cp = None if cp is None or cp == "" else float(cp)
        mate = None if mate is None or mate == "" else float(mate)
        if not board.is_valid() or move not in board.legal_moves:
            return None
        if (cp is None) == (mate is None):
            return None
        if not math.isfinite(cp if cp is not None else mate):
            return None
        return {**row, "fen": board.fen(), "best_move": move.uci(),
                "cp": cp, "mate": mate}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def extract_position(record):
    try:
        evaluations = record.get("evals", [])
        if not evaluations:
            return None
        evaluation = max(evaluations, key=lambda item: item["depth"])
        variations = evaluation.get("pvs", [])
        if not variations or not variations[0].get("line", "").split():
            return None
        best = variations[0]
        fen = record["fen"]
        return clean_position({
            "fen": fen,
            "best_move": best["line"].split()[0],
            "cp": best.get("cp"),
            "mate": best.get("mate"),
            "depth": evaluation.get("depth"),
            "knodes": evaluation.get("knodes"),
            "turn": fen.split()[1],
            "num_variations": len(variations),
        })
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None


def download_dataset():
    start = time.perf_counter()
    RAW_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = RAW_DATASET_PATH.with_suffix(".part")
    fields = ["fen", "best_move", "cp", "mate", "depth", "knodes",
              "turn", "num_variations"]
    seen = set()
    rejected = duplicates = 0

    with temp_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        with tqdm(total=DATASET_SIZE, desc="Collecting", unit="pos") as progress:
            # Используем локальный CSV; большой архив целиком не скачиваем.
            if RAW_DATASET_PATH.exists():
                with RAW_DATASET_PATH.open(newline="", encoding="utf-8") as cached:
                    for row in csv.DictReader(cached):
                        row = clean_position(row)
                        if row is None:
                            rejected += 1
                            continue
                        key = " ".join(row["fen"].split()[:4])
                        if key in seen:
                            duplicates += 1
                            continue
                        seen.add(key)
                        writer.writerow(row)
                        progress.update(1)
                        if len(seen) == DATASET_SIZE:
                            break
            print(f"Reused {len(seen):,} local positions", flush=True)

            if len(seen) < DATASET_SIZE:
                with requests.get(DATASET_URL, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    with zstd.ZstdDecompressor().stream_reader(response.raw) as reader:
                        with io.TextIOWrapper(reader, encoding="utf-8") as stream:
                            for line in stream:
                                try:
                                    row = extract_position(json.loads(line))
                                except json.JSONDecodeError:
                                    row = None
                                if row is None:
                                    rejected += 1
                                    continue
                                key = " ".join(row["fen"].split()[:4])
                                if key in seen:
                                    duplicates += 1
                                    continue
                                seen.add(key)
                                writer.writerow(row)
                                progress.update(1)
                                if len(seen) == DATASET_SIZE:
                                    break
    if len(seen) != DATASET_SIZE:
        raise RuntimeError(f"Only {len(seen):,} valid positions collected")
    temp_path.replace(RAW_DATASET_PATH)
    print(f"Saved {len(seen):,} positions to {RAW_DATASET_PATH}")
    print(f"Rejected: {rejected:,}; duplicates: {duplicates:,}")
    print(f"Download time: {time.perf_counter() - start:.2f} sec")


if __name__ == "__main__":
    download_dataset()

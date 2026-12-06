
import csv
import io
import json

import chess
import requests
import zstandard as zstd

from tqdm import tqdm

from config import (
    DATASET_URL,
    DATASET_SIZE,
    RAW_DATASET_PATH,
)


def extract_position(record):
    try:
        fen = record["fen"]
        board = chess.Board(fen)

        if not board.is_valid():
            return None

        evaluations = record.get("evals", [])

        if not evaluations:
            return None

        best_eval = max(
            evaluations,
            key=lambda x: x["depth"]
        )

        pvs = best_eval.get("pvs", [])

        if not pvs:
            return None

        best_pv = pvs[0]
        line = best_pv.get("line", "").split()

        if not line:
            return None

        # Validate move and normalize castling notation
        move = board.parse_uci(line[0])

        if move not in board.legal_moves:
            return None

        cp = best_pv.get("cp")
        mate = best_pv.get("mate")

        if (cp is None) == (mate is None):
            return None

        return {
            "fen": board.fen(),
            "best_move": move.uci(),
            "cp": cp,
            "mate": mate,
            "depth": best_eval.get("depth"),
            "knodes": best_eval.get("knodes"),
            "turn": "w" if board.turn else "b",
            "num_variations": len(pvs),
        }

    except (ValueError, KeyError, TypeError):
        return None


def download_dataset():

    RAW_DATASET_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = RAW_DATASET_PATH.with_suffix(".part")

    fields = [
        "fen",
        "best_move",
        "cp",
        "mate",
        "depth",
        "knodes",
        "turn",
        "num_variations",
    ]

    seen = set()
    accepted = 0
    rejected = 0
    duplicates = 0

    print("=" * 50)
    print("MINI ALPHAZERO - DATASET DOWNLOAD")
    print("=" * 50)
    print(f"Target: {DATASET_SIZE:,} positions")
    print(f"Source: {DATASET_URL}")
    print()

    with requests.get(
        DATASET_URL,
        stream=True,
        timeout=(30, 120)
    ) as response:

        response.raise_for_status()

        decompressor = zstd.ZstdDecompressor()

        with decompressor.stream_reader(
            response.raw
        ) as reader:

            with io.TextIOWrapper(
                reader,
                encoding="utf-8"
            ) as stream:

                with open(
                    temp_path,
                    "w",
                    newline="",
                    encoding="utf-8"
                ) as file:

                    writer = csv.DictWriter(
                        file,
                        fieldnames=fields
                    )

                    writer.writeheader()

                    with tqdm(
                        total=DATASET_SIZE,
                        desc="Downloading",
                        unit="pos"
                    ) as progress:

                        for line in stream:

                            try:
                                record = json.loads(line)
                            except json.JSONDecodeError:
                                rejected += 1
                                continue

                            row = extract_position(record)

                            if row is None:
                                rejected += 1
                                continue

                            # Ignore move counters when
                            # checking duplicate positions
                            position_key = " ".join(
                                row["fen"].split()[:4]
                            )

                            if position_key in seen:
                                duplicates += 1
                                continue

                            seen.add(position_key)

                            writer.writerow(row)

                            accepted += 1
                            progress.update(1)

                            if accepted >= DATASET_SIZE:
                                break

    if accepted != DATASET_SIZE:
        raise RuntimeError(
            f"Only {accepted:,} positions collected"
        )

    temp_path.replace(RAW_DATASET_PATH)

    print()
    print("=" * 50)
    print("DOWNLOAD COMPLETED")
    print("=" * 50)

    print(f"Valid positions: {accepted:,}")
    print(f"Rejected positions: {rejected:,}")
    print(f"Duplicates removed: {duplicates:,}")
    print(f"Saved to: {RAW_DATASET_PATH}")

    size_mb = RAW_DATASET_PATH.stat().st_size / 1024**2

    print(f"File size: {size_mb:.2f} MB")


if __name__ == "__main__":
    download_dataset()

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from config import PROCESSED_DIR, BATCH_SIZE


class ChessDataset(Dataset):
    def __init__(self, split):
        # Массивы остаются на диске; float32 создаётся только для одной позиции.
        self.X = np.load(PROCESSED_DIR / f"X_{split}.npy", mmap_mode="r")
        self.y_policy = np.load(PROCESSED_DIR / f"y_policy_{split}.npy", mmap_mode="r")
        self.y_value = np.load(PROCESSED_DIR / f"y_value_{split}.npy", mmap_mode="r")
        assert len(self.X) == len(self.y_policy) == len(self.y_value)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        board = torch.from_numpy(self.X[idx].astype(np.float32))
        policy = torch.tensor(self.y_policy[idx], dtype=torch.long)
        value = torch.tensor(self.y_value[idx], dtype=torch.float32)
        return board, policy, value


def create_dataloaders(batch_size=BATCH_SIZE):
    loaders = []
    for split in ["train", "val", "test"]:
        loaders.append(DataLoader(
            ChessDataset(split), batch_size=batch_size,
            shuffle=(split == "train"), num_workers=0))
    return tuple(loaders)

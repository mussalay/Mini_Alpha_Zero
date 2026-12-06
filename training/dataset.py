
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from config import PROCESSED_DIR, BATCH_SIZE


class ChessDataset(Dataset):

    def __init__(self, split):

        self.X = np.load(
            PROCESSED_DIR / f"X_{split}.npy",
            mmap_mode="r"
        )

        self.y_policy = np.load(
            PROCESSED_DIR / f"y_policy_{split}.npy",
            mmap_mode="r"
        )

        self.y_value = np.load(
            PROCESSED_DIR / f"y_value_{split}.npy",
            mmap_mode="r"
        )

        assert len(self.X) == len(self.y_policy)
        assert len(self.X) == len(self.y_value)

    def __len__(self):

        return len(self.X)

    def __getitem__(self, idx):

        board = torch.from_numpy(
            self.X[idx].astype(np.float32)
        )

        policy = torch.tensor(
            self.y_policy[idx],
            dtype=torch.long
        )

        value = torch.tensor(
            self.y_value[idx],
            dtype=torch.float32
        )

        return board, policy, value


def create_dataloaders(batch_size=BATCH_SIZE):

    train_dataset = ChessDataset("train")
    val_dataset = ChessDataset("val")
    test_dataset = ChessDataset("test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":

    train_loader, val_loader, test_loader = (
        create_dataloaders()
    )

    print("Train:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Test:", len(test_loader.dataset))

    X, policy, value = next(iter(train_loader))

    print("\nBATCH INFORMATION")
    print("Board:", X.shape)
    print("Policy:", policy.shape)
    print("Value:", value.shape)

    print("\nDataLoader test passed!")

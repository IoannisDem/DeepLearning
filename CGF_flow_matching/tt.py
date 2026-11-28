import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2


def main():
    batch_size = 32

    train_data = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                v2.RandomHorizontalFlip(),
            ]
        ),
    )
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    x, y = next(iter(train_loader))
    print("Done")


if __name__ == "__main__":
    main()

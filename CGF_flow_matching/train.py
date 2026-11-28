import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
from loss_fn import CFGLoss
from model.unet import UNet


def train(model, loader, loss_fn, optimizer, device, epoch, conditioning_prob=0.2):
    model.train()
    total_loss = 0
    for batch, (x, y) in enumerate(loader):
        x = x.to(device)
        t = torch.rand(x.shape[0], 1, 1, 1, device=device)
        eps = torch.randn_like(x)

        x_noisy = (t * x) + ((1 - t) * eps)
        y_mask = torch.rand(y.shape[0]) < conditioning_prob
        y[y_mask] = 10
        y = y.to(device)

        optimizer.zero_grad()
        u_observed = model(x_noisy, t, y)
        loss = loss_fn(x, eps, u_observed)
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            print(f"Epoch {epoch}, Batch {batch}, Loss {loss.item()}")

        total_loss += loss.item()

    epoch_loss = total_loss / len(loader)
    print(f"Epoch {epoch}, Loss {epoch_loss}")


def validate(model, loader, loss_fn, device, epoch):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch, (x, y) in enumerate(loader):
            x = x.to(device)
            y = y.to(device)
            t = torch.rand(x.shape[0], 1, 1, 1, device=device)
            eps = torch.randn_like(x)

            x_noisy = (t * x) + ((1 - t) * eps)
            u_observed = model(x_noisy, t, y)
            loss = loss_fn(x, eps, u_observed)
            total_loss += loss.item()
            if batch % 100 == 0:
                print(f"Epoch {epoch}, Batch {batch}, Loss {loss.item()}")

    epoch_loss = total_loss / len(loader)
    print(f"Epoch {epoch}, Loss {epoch_loss}")


def main():
    batch_size = 32
    num_epochs = 20
    conditioning_prob = 0.2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, channels=(64, 128, 256)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = CFGLoss().to(device)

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

    test_data = datasets.CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        ),
    )
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    for epoch in range(num_epochs):
        train(model, train_loader, loss_fn, optimizer, device, epoch, conditioning_prob)
        validate(model, test_loader, loss_fn, device, epoch)


if __name__ == "__main__":
    main()

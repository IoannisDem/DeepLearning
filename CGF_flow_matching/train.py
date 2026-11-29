import dataclasses
import os
from typing import Literal

import torch
import torch.optim as optim
import wandb
from dotenv import find_dotenv, load_dotenv
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
from torchvision.utils import make_grid
from loss_fn import FlowMatchingLoss
from model.unet import UNet


@dataclasses.dataclass
class LossMetric:
    round_: int
    value: float


@dataclasses.dataclass
class LossDetails:
    epoch: LossMetric
    step: LossMetric
    type_: Literal["train", "validation"]


def train(
    model, loader, loss_fn, optimizer, device, epoch, step, conditioning_prob=0.2
):
    model.train()
    total_loss = 0
    last_loss = 0.0
    for batch, (x, y) in enumerate(loader):
        x = x.to(device)
        t = torch.rand(x.shape[0], 1, 1, 1, device=device)
        eps = torch.randn_like(x)

        x_noisy = (t * x) + ((1 - t) * eps)
        y = y.to(device).clone()
        drop_mask = torch.rand(y.shape[0], device=device) < conditioning_prob
        y[drop_mask] = 10

        optimizer.zero_grad()
        u_observed = model(x_noisy, t, y)
        loss = loss_fn(x, eps, u_observed)
        loss.backward()
        optimizer.step()
        step += 1
        last_loss = loss.item()

        if batch % 100 == 0:
            print(f"Epoch {epoch}, Batch {batch}, Loss {last_loss}")
            wandb.log({"train/loss": last_loss, "epoch": epoch}, step=step)

        total_loss += last_loss

    epoch_loss = total_loss / len(loader)
    print(f"Epoch {epoch}, Loss {epoch_loss}")
    return LossDetails(
        epoch=LossMetric(epoch, epoch_loss),
        step=LossMetric(step, last_loss),
        type_="train",
    )


@torch.no_grad()
def generate_image(model, label, steps=50):
    device = next(model.parameters()).device
    y = torch.tensor([label], device=device)
    x = torch.randn(1, 3, 32, 32, device=device)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((1, 1, 1, 1), i * dt, device=device)
        x = x + dt * model(x, t, y)
    return x


@torch.no_grad()
def _sample_grid(model, loader, device, n=4):
    originals, labels = next(iter(loader))
    originals = originals[:n].to(device)
    labels = labels[:n].to(device)
    generated = torch.cat([generate_image(model, int(label)) for label in labels])
    comparison = torch.cat([originals, generated])
    comparison = (comparison.clamp(-1, 1) + 1) / 2
    return make_grid(comparison.cpu(), nrow=n)


def validate(model, loader, loss_fn, device, epoch, step):
    model.eval()
    total_loss = 0
    last_loss = 0.0

    with torch.no_grad():
        for batch, (x, y) in enumerate(loader):
            x = x.to(device)
            y = y.to(device)
            t = torch.rand(x.shape[0], 1, 1, 1, device=device)
            eps = torch.randn_like(x)

            x_noisy = (t * x) + ((1 - t) * eps)
            u_observed = model(x_noisy, t, y)
            loss = loss_fn(x, eps, u_observed)
            last_loss = loss.item()
            total_loss += last_loss
            step += 1
            if batch % 100 == 0:
                print(f"Epoch {epoch}, Batch {batch}, Loss {last_loss}")
                wandb.log({"val/loss": last_loss, "epoch": epoch}, step=step)

    grid = _sample_grid(model, loader, device)
    step += 1
    wandb.log({"grid": wandb.Image(grid * 255)}, step=step)

    epoch_loss = total_loss / len(loader)
    print(f"Epoch {epoch}, Loss {epoch_loss}")
    return LossDetails(
        epoch=LossMetric(epoch, epoch_loss),
        step=LossMetric(step, last_loss),
        type_="validation",
    )


def main():
    load_dotenv(find_dotenv())
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("Set WANDB_API_KEY in the repo .env file.")

    batch_size = 32
    num_epochs = 20
    conditioning_prob = 0.2
    learning_rate = 1e-4
    channels = (64, 128, 256)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, channels=channels).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = FlowMatchingLoss().to(device)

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

    wandb.init(
        project="cfg-flow-matching",
        config={
            "in_channels": 3,
            "channels": channels,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "epochs": num_epochs,
            "conditioning_prob": conditioning_prob,
            "optimizer": "adam",
            "dataset": "CIFAR10",
        },
    )
    wandb.define_metric("epoch")
    wandb.define_metric("loss/*", step_metric="epoch")

    step = 0
    epochs = []
    train_losses = []
    val_losses = []
    for epoch in range(num_epochs):
        train_details = train(
            model,
            train_loader,
            loss_fn,
            optimizer,
            device,
            epoch,
            step,
            conditioning_prob,
        )
        val_details = validate(
            model, test_loader, loss_fn, device, epoch, train_details.step.round_
        )
        epochs.append(train_details.epoch.round_)
        train_losses.append(train_details.epoch.value)
        val_losses.append(val_details.epoch.value)
        step = val_details.step.round_ + 1
        wandb.log(
            {
                "epoch": epoch,
                "loss/train": train_details.epoch.value,
                "loss/val": val_details.epoch.value,
                "epoch_loss": wandb.plot.line_series(
                    xs=[epochs, epochs],
                    ys=[train_losses, val_losses],
                    keys=["train", "val"],
                    title="Epoch loss",
                    xname="epoch",
                ),
            },
            step=step,
        )
    wandb.finish()


if __name__ == "__main__":
    main()

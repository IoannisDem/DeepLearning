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
class Config:
    batch_size: int = 32
    num_epochs: int = 20
    conditioning_prob: float = 0.2
    learning_rate: float = 1e-4
    in_channels: int = 3
    channels: tuple[int, ...] = (64, 128, 256)
    num_classes: int = 10
    null_class: int = 10
    guidance_scale: float = 3.0
    sample_steps: int = 50
    recon_times: tuple[float, ...] = (0.0, 0.1, 0.3, 0.5)
    grid_n: int = 4
    grid_scale: int = 8
    optimizer: str = "adam"
    dataset: str = "CIFAR10"


@dataclasses.dataclass
class LossMetric:
    round_: int
    value: float


@dataclasses.dataclass
class LossDetails:
    epoch: LossMetric
    step: LossMetric
    type_: Literal["train", "validation"]


def train(model, loader, loss_fn, optimizer, device, epoch, step, config: Config):
    model.train()
    total_loss = 0
    last_loss = 0.0
    for batch, (x, y) in enumerate(loader):
        x = x.to(device)
        t = torch.rand(x.shape[0], 1, 1, 1, device=device)
        eps = torch.randn_like(x)

        x_noisy = (t * x) + ((1 - t) * eps)
        y = y.to(device).clone()
        drop_mask = torch.rand(y.shape[0], device=device) < config.conditioning_prob
        y[drop_mask] = config.null_class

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


def _velocity(model, x, t, y, null_class, guidance_scale=1.0):
    v_cond = model(x, t, y)
    if guidance_scale == 1.0:
        return v_cond
    y_uncond = torch.full_like(y, null_class)
    v_uncond = model(x, t, y_uncond)
    return v_uncond + guidance_scale * (v_cond - v_uncond)


def _integrate(model, x, y, t_start, steps, null_class, guidance_scale=1.0):
    if steps <= 0:
        return x
    dt = (1.0 - t_start) / steps
    for i in range(steps):
        t = torch.full(
            (x.shape[0], 1, 1, 1), t_start + i * dt, device=x.device, dtype=x.dtype
        )
        x = x + dt * _velocity(model, x, t, y, null_class, guidance_scale)
    return x


@torch.no_grad()
def reconstruct_images(model, x, y, t_start, config: Config):
    x_t = t_start * x + (1.0 - t_start) * torch.randn_like(x)
    n_steps = int(round(config.sample_steps * (1.0 - t_start)))
    return _integrate(model, x_t, y, t_start, n_steps, config.null_class)


@torch.no_grad()
def generate_images(model, device, config: Config):
    n = config.grid_n
    y = torch.randint(0, config.num_classes, (n,), device=device)
    x = torch.randn(n, 3, 32, 32, device=device)
    return _integrate(
        model, x, y, 0.0, config.sample_steps, config.null_class, config.guidance_scale
    )


def _to_grid(images, nrow, scale):
    images = (images.clamp(-1, 1) + 1) / 2
    grid = make_grid(images.cpu(), nrow=nrow)
    return torch.nn.functional.interpolate(
        grid.unsqueeze(0), scale_factor=scale, mode="bilinear", align_corners=False
    ).squeeze(0)


@torch.no_grad()
def log_eval_images(model, loader, device, step, config: Config):
    n = config.grid_n
    originals, labels = next(iter(loader))
    originals = originals[:n].to(device)
    labels = labels[:n].to(device)

    rows = [originals]
    for t_start in config.recon_times:
        rows.append(reconstruct_images(model, originals, labels, t_start, config))
    rows.append(generate_images(model, device, config))

    recon_caption = " / ".join(str(t) for t in config.recon_times)
    wandb.log(
        {
            "grid": wandb.Image(
                _to_grid(torch.cat(rows), n, config.grid_scale) * 255,
                caption=f"rows: orig, recon t={recon_caption}, CFG samples",
            )
        },
        step=step,
    )


def validate(model, loader, loss_fn, device, epoch, step, config: Config):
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

    step += 1
    log_eval_images(model, loader, device, step, config)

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

    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(
        in_channels=config.in_channels,
        channels=config.channels,
        num_classes=config.num_classes,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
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
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True)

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
    test_loader = DataLoader(test_data, batch_size=config.batch_size, shuffle=False)

    wandb.init(project="cfg-flow-matching", config=dataclasses.asdict(config))
    wandb.define_metric("epoch")
    wandb.define_metric("loss/*", step_metric="epoch")

    step = 0
    epochs = []
    train_losses = []
    val_losses = []
    for epoch in range(config.num_epochs):
        train_details = train(
            model,
            train_loader,
            loss_fn,
            optimizer,
            device,
            epoch,
            step,
            config,
        )
        val_details = validate(
            model,
            test_loader,
            loss_fn,
            device,
            epoch,
            train_details.step.round_,
            config,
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

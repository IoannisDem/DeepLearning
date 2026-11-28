import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(
        self, channel_in: int, channel_out: int, padding: int = 1, stride: int = 1
    ):
        super().__init__()

        self._covn = nn.Sequential(
            nn.GroupNorm(
                num_groups=8, num_channels=channel_in, padding=padding, stride=stride
            ),
            nn.SiLU(),
            nn.Conv2d(
                channel_in, channel_out, kernel_size=3, padding=padding, stride=stride
            ),
        )

    def forward(self, x: torch.Tensor):
        return self._conv(x)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor):
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")

        return self.conv(x)

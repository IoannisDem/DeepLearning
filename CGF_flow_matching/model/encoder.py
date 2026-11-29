import torch
import torch.nn as nn
from model.blocks import ResBlock
from model.utils import Downsample


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, embedding_dim: int):
        super().__init__()

        self.resblock = ResBlock(in_channels, out_channels, embedding_dim)
        self.downsample = Downsample(out_channels)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor):
        skip = self.resblock(x, embedding)
        return self.downsample(skip), skip


class Encoder(nn.Module):
    def __init__(self, channel_dims: list[int], embedding_dim: int):
        super().__init__()

        self.blocks = nn.ModuleList(
            EncoderBlock(in_ch, out_ch, embedding_dim)
            for in_ch, out_ch in zip(channel_dims, channel_dims[1:])
        )

    def forward(self, x: torch.Tensor, embedding: torch.Tensor):
        skips = []
        for block in self.blocks:
            x, skip = block(x, embedding)
            skips.append(skip)
        return x, skips

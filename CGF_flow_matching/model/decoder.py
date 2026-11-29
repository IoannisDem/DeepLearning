import torch
import torch.nn as nn
from model.blocks import ResBlock
from model.utils import Upsample


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, embedding_dim: int):
        super().__init__()

        self.upsample = Upsample(in_channels)
        self.resblock = ResBlock(in_channels + in_channels, out_channels, embedding_dim)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, embedding: torch.Tensor):
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        return self.resblock(x, embedding)


class Decoder(nn.Module):
    def __init__(self, channels: list[int], embedding_dim: int):
        super().__init__()

        incoming = list(reversed(channels))
        outgoing = incoming[1:] + [channels[0]]

        self.blocks = nn.ModuleList(
            DecoderBlock(in_ch, out_ch, embedding_dim)
            for in_ch, out_ch in zip(incoming, outgoing)
        )

    def forward(
        self, x: torch.Tensor, skips: list[torch.Tensor], embedding: torch.Tensor
    ):
        for block, skip in zip(self.blocks, reversed(skips)):
            x = block(x, skip, embedding)
        return x

import torch
import torch.nn as nn

from model.blocks import ResBlock


class Bottleneck(nn.Module):
    def __init__(
        self,
        channels: int,
        embedding_dim: int,
    ):
        super().__init__()

        self._resblock1 = ResBlock(
            channels, channels, embedding_dim
        )

        self._resblock2 = ResBlock(
            channels, channels, embedding_dim
        )

    def forward(self, x: torch.Tensor, embedding: torch.Tensor):

        x = self._resblock1(x, embedding)
        x = self._resblock2(x, embedding)

        return x
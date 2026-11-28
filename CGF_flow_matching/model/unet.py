import torch
import torch.nn as nn

from model.blocks import ClassEmbedding, TimeEmbedding
from model.bottleneck import Bottleneck
from model.decoder import Decoder
from model.encoder import Encoder
from model.utils import group_count


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_classes: int = 10,
        embedding_dim: int = 256,
        channels: tuple[int, ...] = (64, 128, 256),
    ):
        super().__init__()

        self.time_embedding = TimeEmbedding(embedding_dim)
        self.class_embedding = ClassEmbedding(num_classes, embedding_dim)

        self.encoder = Encoder([in_channels, *channels], embedding_dim)
        self.bottleneck = Bottleneck(channels[-1], embedding_dim)
        self.decoder = Decoder(list(channels), embedding_dim)

        self.output = nn.Sequential(
            nn.GroupNorm(group_count(channels[0]), channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor):
        embedding = self.time_embedding(t) + self.class_embedding(y)
        x, skips = self.encoder(x, embedding)
        x = self.bottleneck(x, embedding)
        x = self.decoder(x, skips, embedding)
        return self.output(x)

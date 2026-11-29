import torch
import torch.nn as nn
from model import utils


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: int = 10000, time_scale: float = 1000.0):
        super().__init__()
        self.time_scale = time_scale
        self.register_buffer(
            "_omega_component", self._get_frequency_component(dim, max_period)
        )
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, 1) * self.time_scale
        t_omega = t * self._omega_component
        emb = torch.cat([torch.sin(t_omega), torch.cos(t_omega)], dim=1)
        return self.mlp(emb)

    def _get_frequency_component(self, dim: int, max_period: int):
        half_dim = dim // 2
        ith = torch.arange(half_dim, dtype=torch.float32)
        log_f = torch.log(torch.tensor(float(max_period))) * (ith / half_dim)
        return torch.exp(-log_f)


class ClassEmbedding(nn.Module):
    def __init__(self, num_classes: int, embed_dim: int):
        super().__init__()

        num_classes_with_null = num_classes + 1
        self._embed_layer = nn.Embedding(num_classes_with_null, embed_dim)

    def forward(self, x):
        return self._embed_layer(x)


class ResBlock(nn.Module):
    def __init__(self, channel_in: int, channel_out: int, embedding_dim: int):
        super().__init__()

        self._covn_1 = utils.ConvBlock(channel_in, channel_out, padding=1, stride=1)
        self._conv_2 = utils.ConvBlock(channel_out, channel_out, padding=1, stride=1)
        self._embedding_mlp = nn.Linear(embedding_dim, channel_out)
        self._skip = nn.Conv2d(channel_in, channel_out, kernel_size=1)

    def forward(self, x, embedding):
        res_x = self._skip(x)
        x = self._covn_1(x)
        embedding = self._embedding_mlp(embedding)
        embedding = embedding[:, :, None, None]
        x = self._conv_2(x + embedding) + res_x
        return x

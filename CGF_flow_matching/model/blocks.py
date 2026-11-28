from turtle import forward
import torch
from torch.autograd import forward_ad
import torch.nn as nn
from model import utils


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.register_buffer(
            "_omega_component", self._get_frequency_component(dim)
        )  # [D//2]

    def forward(self, t: torch.Tensor):
        t = t.view(-1, 1)
        t_omega = t * self._omega_component
        emb = torch.cat([torch.sin(t_omega), torch.cos(t_omega)], dim=1)
        return emb  # BxD

    def _get_frequency_component(self, dim: int):
        # based on paper: Attention is all you need
        half_dim = dim // 2
        ith = torch.arange(half_dim, dtype=torch.float32)
        log_f = torch.log(torch.tensor(10000.0)) * ((2 * ith) / dim)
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

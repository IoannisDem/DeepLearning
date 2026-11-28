import torch
import torch.nn as nn

class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("_omega_component", self._get_frequency_component(dim)) # [D//2]

    def forward(self, t: torch.Tensor):
        t = t.view(-1, 1)
        t_omega = t * self._omega_component
        emb = torch.cat([torch.sin(t_omega), torch.cos(t_omega)], dim=1)
        return emb


    def _get_frequency_component(self, dim: int):
        # based on paper: Attention is all you need
        half_dim = dim//2
        ith = torch.arange(half_dim, dtype=torch.float32)
        log_f = torch.log(10000) * ((2*ith)/dim)
        return torch.exp(-log_f)
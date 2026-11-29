import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowMatchingLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, z, eps, u_observed):
        u_target = z - eps
        return F.mse_loss(u_target, u_observed)

import torch.nn as nn
from typing import Tuple
import torch

class PINN(nn.Module):
    def __init__(self, layers: Tuple[int]):
        super().__init__()

        self.net = []
        for i in range(len(layers) - 1):
            self.net.append(nn.Linear(layers[i], layers[i + 1]))
            if i != len(layers) - 2:
                self.net.append(nn.Tanh())

        self.net = nn.Sequential(*self.net)

    def forward(self, x: torch.Tensor):
        return self.net(x)


def physics_residual(model: nn.Module, X: torch.Tensor, t_air: torch.Tensor):
    X.requires_grad_(True)

    t_pred = model(X)
    dTdt = torch.autograd.grad(t_pred, X, torch.ones_like(t_pred), create_graph=True)[0]
    k = 0.1

    residual = dTdt - k * (t_air - t_pred)
    return residual

    

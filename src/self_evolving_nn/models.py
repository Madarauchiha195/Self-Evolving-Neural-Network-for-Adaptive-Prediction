from __future__ import annotations

import torch
from torch import nn

ACTIVATIONS = ("relu", "tanh")


class BaselineNN(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def _activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


def build_model_from_genome(genome: dict, input_dim: int) -> nn.Module:
    layers: list[nn.Module] = []
    previous_dim = input_dim
    num_layers = int(genome["num_layers"])

    for idx in range(num_layers):
        units = int(genome["neurons"][idx])
        layers.append(nn.Linear(previous_dim, units))
        layers.append(_activation(genome["activations"][idx]))
        dropout = float(genome["dropouts"][idx])
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        previous_dim = units

    layers.append(nn.Linear(previous_dim, 1))
    return nn.Sequential(*layers)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

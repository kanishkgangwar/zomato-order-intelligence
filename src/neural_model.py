import torch
from torch import nn


class CancelMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu"
                )
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x).squeeze(-1)


def verify_parameter_count(model, input_dim):

    manual_count = (
        input_dim * 64 + 64
        + 64 * 32 + 32
        + 32 * 1 + 1
        + 2 * 64
        + 2 * 32
    )

    actual_count = sum(
        p.numel()
        for p in model.parameters()
    )

    assert manual_count == actual_count

    return manual_count, actual_count
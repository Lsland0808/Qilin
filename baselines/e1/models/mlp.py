import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.head = nn.Linear(64, 1)

    def context(self, x, mask):
        return x

    def forward(self, x, mask, base):
        h = self.context(self.encoder(x), mask)
        return (base + self.head(h).squeeze(-1)).masked_fill(mask, -1e9)


def listnet(scores, y, mask):
    target = torch.softmax(y.masked_fill(mask, -1e9), dim=-1)
    return (
        -(target * torch.log_softmax(scores.masked_fill(mask, -1e9), dim=-1))
        .sum(-1)
        .mean()
    )

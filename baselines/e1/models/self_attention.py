from torch import nn

from models.mlp import MLP


class Attention(MLP):
    def __init__(self, d):
        super().__init__(d)
        self.attn = nn.MultiheadAttention(64, 4, dropout=0.1, batch_first=True)

    def context(self, x, mask):
        return x + self.attn(x, x, x, key_padding_mask=mask, need_weights=False)[0]

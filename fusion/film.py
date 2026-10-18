import torch
from torch import nn


class FiLM(nn.Module):
    name = "FiLM"
    kind = "hidden"
    site = "last_block_input"

    def __init__(self, d_text, d_meta, d_model, hidden=32):
        super().__init__()
        self.fc1 = nn.Linear(d_text + d_meta, hidden)
        self.fc2 = nn.Linear(hidden, 2 * d_model)
        # zero output layer, so the fusion starts as the exact identity
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h, z, u, mask):
        g, b = self.fc2(nn.functional.gelu(self.fc1(torch.cat([z, u], -1)))).chunk(2, -1)
        return h + mask * (g[:, None] * h + b[:, None])

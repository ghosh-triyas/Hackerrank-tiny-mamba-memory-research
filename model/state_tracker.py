import torch
import torch.nn as nn

from model.mamba_minimal import Mamba, ModelArgs


class StateTracker(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Mamba(ModelArgs(
            d_model=32, n_layer=1, d_state=8,
            expand=2, d_conv=4, vocab_size=41
        ))
        self.head = nn.Linear(32, 5)

    def forward(self, tokens):
        x = self.backbone.embedding(tokens)
        for layer in self.backbone.layers:
            x = layer(x)
        x = self.backbone.norm_f(x)
        return self.head(x)



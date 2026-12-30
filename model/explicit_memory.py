# model/explicit_memory.py
import torch
import torch.nn as nn

from generate_dataset import KEYS, NUM_VALUES
from model.state_tracker import StateTracker

QUERY_BASE = 33
NUM_KEYS = len(KEYS)


def compute_queried_value(input_ids):
    """Deterministic, non-learned 'last write wins' scan over input_ids:
    for every position, returns the true current value (0=unset, 1..NUM_VALUES
    otherwise) of whichever key is being queried there. Fully vectorized
    (loops only over the 8 keys, not over sequence length) via cummax --
    no gradient involved since this only touches the integer input_ids.
    """
    b, l = input_ids.shape
    device = input_ids.device
    positions = torch.arange(l, device=device).unsqueeze(0).expand(b, l)

    current_value = torch.zeros(b, l, NUM_KEYS, dtype=torch.long, device=device)
    for k in range(NUM_KEYS):
        lo = 1 + k * NUM_VALUES
        hi = lo + NUM_VALUES
        is_set_k = (input_ids >= lo) & (input_ids < hi)
        val_k = torch.where(is_set_k, input_ids - lo + 1, torch.zeros_like(input_ids))
        idx_if_set = torch.where(is_set_k, positions, torch.full_like(positions, -1))
        last_set_idx = torch.cummax(idx_if_set, dim=1).values
        safe_idx = last_set_idx.clamp(min=0)
        gathered_val = torch.gather(val_k, 1, safe_idx)
        current_value[:, :, k] = torch.where(last_set_idx >= 0, gathered_val, torch.zeros_like(gathered_val))

    query_key_idx = torch.where(
        (input_ids >= QUERY_BASE) & (input_ids < QUERY_BASE + NUM_KEYS),
        input_ids - QUERY_BASE,
        torch.full_like(input_ids, -1),
    )
    safe_key_idx = query_key_idx.clamp(min=0).unsqueeze(-1)
    queried_value = torch.gather(current_value, 2, safe_key_idx).squeeze(-1)
    queried_value = torch.where(query_key_idx >= 0, queried_value, torch.zeros_like(queried_value))
    return queried_value


class StateTrackerExplicitMemory(nn.Module):
    """Mamba backbone (unchanged) + an explicit, deterministically-addressed
    per-key memory channel concatenated in before the classification head."""

    def __init__(self, mem_dim=16):
        super().__init__()
        self.backbone_model = StateTracker()
        d_model = self.backbone_model.head.in_features
        n_classes = self.backbone_model.head.out_features
        self.value_embed = nn.Embedding(NUM_VALUES + 1, mem_dim)  # 0=unset, 1..4=values
        self.head = nn.Linear(d_model + mem_dim, n_classes)

    def forward(self, input_ids):
        backbone = self.backbone_model.backbone
        x = backbone.embedding(input_ids)
        for layer in backbone.layers:
            x = layer(x)
        x = backbone.norm_f(x)                             # (b, l, 32) -- same stop-short as StateTracker.forward()

        queried_value = compute_queried_value(input_ids)    # (b, l), deterministic, no grad
        mem = self.value_embed(queried_value)                # (b, l, mem_dim)
        return self.head(torch.cat([x, mem], dim=-1))
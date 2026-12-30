import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from generate_dataset import KEYS
from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/baseline.pt"
DATA_PATH = sys.argv[2] if len(sys.argv) > 2 else "sample_data/dataset/train.jsonl.gz"
QUERY_BASE = 33  # QUERY(key) = 33 + KEYS.index(key)

device = torch.device("cpu")
model = StateTracker().to(device)
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()

mixer = model.backbone.layers[0].mixer
norm = model.backbone.layers[0].norm
embedding = model.backbone.embedding
args = mixer.args


def extract_B_C(input_ids):
    """No-grad forward-prefix reimplementation: embedding -> norm -> in_proj
    -> conv1d -> silu -> x_proj -> split into (delta_raw, B, C)."""
    with torch.no_grad():
        x = embedding(input_ids)
        x = norm(x)
        x_and_res = mixer.in_proj(x)
        x_in, _res = x_and_res.chunk(2, dim=-1)
        x_in_t = x_in.transpose(1, 2)
        x_conv = mixer.conv1d(x_in_t)[..., :x_in_t.shape[-1]]
        x_conv = x_conv.transpose(1, 2)
        x_act = F.silu(x_conv)
        x_dbl = mixer.x_proj(x_act)
        delta_raw, B, C = x_dbl.split([args.dt_rank, args.d_state, args.d_state], dim=-1)
    return B, C


ds = StateTrackingDataset(DATA_PATH)
loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)

c_sum = {k: torch.zeros(args.d_state) for k in KEYS}
c_count = {k: 0 for k in KEYS}

for batch in loader:
    input_ids = batch["input_ids"].to(device)
    lengths = batch["lengths"]
    _, C = extract_B_C(input_ids)  # (b, l, n)
    for i in range(input_ids.size(0)):
        length = lengths[i].item()
        ids = input_ids[i, :length]
        for t in range(length):
            tok = ids[t].item()
            if QUERY_BASE <= tok < QUERY_BASE + len(KEYS):
                key = KEYS[tok - QUERY_BASE]
                c_sum[key] += C[i, t]
                c_count[key] += 1

c_mean = {k: (c_sum[k] / c_count[k]) for k in KEYS}

print(f"[{CKPT}] data={DATA_PATH}")
print("QUERY(key) occurrence counts:", {k: c_count[k] for k in KEYS})
print()
print("Pairwise cosine similarity of mean C-direction at QUERY(key), across keys:")
print("      " + "  ".join(f"{k:>6}" for k in KEYS))
for k1 in KEYS:
    row = [f"{F.cosine_similarity(c_mean[k1].unsqueeze(0), c_mean[k2].unsqueeze(0)).item():6.3f}" for k2 in KEYS]
    print(f"{k1:>4}: " + "  ".join(row))
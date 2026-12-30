import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker
from generate_dataset import KEYS, NUM_VALUES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_token(token_id):
    if token_id == 0:
        return ("NOOP", None, None)
    if 1 <= token_id <= 32:
        idx = token_id - 1
        key_idx = idx // NUM_VALUES
        val = (idx % NUM_VALUES) + 1
        return ("SET", KEYS[key_idx], val)
    if 33 <= token_id <= 40:
        key_idx = token_id - 33
        return ("QUERY", KEYS[key_idx], None)
    return ("UNK", None, None)


def load_model(checkpoint_path):
    model = StateTracker().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def extract_B(model, input_ids):
    """B at every position, shape (b, l, n). B is produced once per position by
    x_proj and is shared across all 64 channels — it's the direction in state-space
    a token's write lands along."""
    mixer = model.backbone.layers[0].mixer

    x_embed = model.backbone.embedding(input_ids)
    x_and_res = mixer.in_proj(x_embed)
    x, _ = x_and_res.split([mixer.args.d_inner, mixer.args.d_inner], dim=-1)

    x_t = x.transpose(1, 2)
    x_t = mixer.conv1d(x_t)[:, :, :x.size(1)]
    x = F.silu(x_t.transpose(1, 2))

    n = mixer.args.d_state
    x_dbl = mixer.x_proj(x)
    delta, B, C = x_dbl.split([mixer.args.dt_rank, n, n], dim=-1)
    return B   # (b, l, n)


def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/baseline.pt"

    ds = StateTrackingDataset("sample_data/dataset/train.jsonl.gz")
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)
    model = load_model(checkpoint_path)

    sums = {k: None for k in KEYS}
    counts = {k: 0 for k in KEYS}

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        B = extract_B(model, input_ids)   # (b, l, n)

        for i in range(input_ids.size(0)):
            seq = input_ids[i].tolist()
            for t, tok in enumerate(seq):
                kind, key, val = decode_token(tok)
                if kind == "SET":
                    vec = B[i, t].cpu()
                    if sums[key] is None:
                        sums[key] = vec.clone()
                    else:
                        sums[key] += vec
                    counts[key] += 1

    print(f"[{checkpoint_path}]  SET-token counts per key:")
    for k in KEYS:
        print(f"  {k}: n={counts[k]}")

    mean_B = torch.stack([sums[k] / counts[k] for k in KEYS])   # (8 keys, n=8)
    unit_B = mean_B / mean_B.norm(dim=1, keepdim=True)
    cos_sim = unit_B @ unit_B.T   # (8, 8)

    print()
    print("Pairwise cosine similarity between keys' average B vectors:")
    header = "      " + "  ".join(f"{k:>6s}" for k in KEYS)
    print(header)
    for i, k in enumerate(KEYS):
        row = "  ".join(f"{cos_sim[i, j].item():6.3f}" for j in range(len(KEYS)))
        print(f"  {k:>3s} {row}")


if __name__ == "__main__":
    main()
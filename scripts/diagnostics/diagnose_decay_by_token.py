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
def extract_mean_decay_per_position(model, input_ids):
    mixer = model.backbone.layers[0].mixer

    x_embed = model.backbone.embedding(input_ids)
    x_and_res = mixer.in_proj(x_embed)
    x, _ = x_and_res.split([mixer.args.d_inner, mixer.args.d_inner], dim=-1)

    x_t = x.transpose(1, 2)
    x_t = mixer.conv1d(x_t)[:, :, :x.size(1)]
    x = F.silu(x_t.transpose(1, 2))

    A = -torch.exp(mixer.A_log.float())
    n = mixer.args.d_state
    x_dbl = mixer.x_proj(x)
    delta, B, C = x_dbl.split([mixer.args.dt_rank, n, n], dim=-1)
    delta = F.softplus(mixer.dt_proj(delta))

    deltaA = torch.exp(torch.einsum('bld,dn->bldn', delta, A))
    return deltaA.mean(dim=(2, 3))


def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/baseline.pt"
    print(f"[{checkpoint_path}]")

    ds = StateTrackingDataset("sample_data/dataset/stress_gap_512.jsonl.gz")
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)
    model = load_model(checkpoint_path)

    buckets = {"NOOP": [], "SET_other": [], "QUERY_other": []}
    focus_set_values = []
    focus_query_values = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        mean_decay = extract_mean_decay_per_position(model, input_ids)

        for i in range(input_ids.size(0)):
            probe_idx = batch["probe_index"][i]
            seq = input_ids[i].tolist()
            for t, tok in enumerate(seq):
                kind, key, val = decode_token(tok)
                decay_val = mean_decay[i, t].item()
                if t == 0:
                    focus_set_values.append(decay_val)
                elif probe_idx is not None and t == probe_idx:
                    focus_query_values.append(decay_val)
                elif kind == "NOOP":
                    buckets["NOOP"].append(decay_val)
                elif kind == "SET":
                    buckets["SET_other"].append(decay_val)
                elif kind == "QUERY":
                    buckets["QUERY_other"].append(decay_val)

    print("Mean A-bar by token type (excluding the one focus SET and the one focus QUERY per sequence):")
    for name, vals in buckets.items():
        t = torch.tensor(vals)
        print(f"  {name:12s}: mean={t.mean().item():.6f}  std={t.std().item():.6f}  n={len(vals)}")

    print()
    print("For reference - A-bar specifically at the two content-bearing positions:")
    t = torch.tensor(focus_set_values)
    print(f"  focus SET  (t=0)        : mean={t.mean().item():.6f}  std={t.std().item():.6f}  n={len(focus_set_values)}")
    t = torch.tensor(focus_query_values)
    print(f"  focus QUERY (probe pos) : mean={t.mean().item():.6f}  std={t.std().item():.6f}  n={len(focus_query_values)}")


if __name__ == "__main__":
    main()
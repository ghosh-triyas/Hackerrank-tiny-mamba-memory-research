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
def extract_channel_magnitude(model, input_ids):
    mixer = model.backbone.layers[0].mixer

    x_embed = model.backbone.embedding(input_ids)
    x_and_res = mixer.in_proj(x_embed)
    x, _ = x_and_res.split([mixer.args.d_inner, mixer.args.d_inner], dim=-1)

    x_t = x.transpose(1, 2)
    x_t = mixer.conv1d(x_t)[:, :, :x.size(1)]
    u = F.silu(x_t.transpose(1, 2))

    n = mixer.args.d_state
    x_dbl = mixer.x_proj(u)
    delta_raw, B, C = x_dbl.split([mixer.args.dt_rank, n, n], dim=-1)
    delta = F.softplus(mixer.dt_proj(delta_raw))

    return (delta * u).abs()


def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/baseline.pt"

    ds = StateTrackingDataset("sample_data/dataset/train.jsonl.gz")
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)
    model = load_model(checkpoint_path)

    vectors = {k: [] for k in KEYS}   # every individual SET-token magnitude vector, not just a running sum

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        mag = extract_channel_magnitude(model, input_ids)

        for i in range(input_ids.size(0)):
            seq = input_ids[i].tolist()
            for t, tok in enumerate(seq):
                kind, key, val = decode_token(tok)
                if kind == "SET":
                    vectors[key].append(mag[i, t].cpu())

    def cos(a, b):
        return (a @ b / (a.norm() * b.norm())).item()

    print(f"[{checkpoint_path}]")
    print("Within-key split-half cosine similarity (ceiling reference: same key, two independent samples):")
    within_vals = []
    for k in KEYS:
        vs = vectors[k]
        half = len(vs) // 2
        mean_a = torch.stack(vs[:half]).mean(dim=0)
        mean_b = torch.stack(vs[half:]).mean(dim=0)
        sim = cos(mean_a, mean_b)
        within_vals.append(sim)
        print(f"  {k}: n={len(vs)}  split-half cos_sim={sim:.3f}")

    print()
    print(f"Within-key ceiling -- mean: {sum(within_vals)/len(within_vals):.3f}  min: {min(within_vals):.3f}")
    print("Compare against the across-key result measured earlier -- mean: 0.922  min: 0.767  max: 0.987")


if __name__ == "__main__":
    main()
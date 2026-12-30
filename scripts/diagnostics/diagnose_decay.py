import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path):
    model = StateTracker().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def extract_decay(model, input_ids):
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
    return deltaA


def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/baseline.pt"
    print(f"[{checkpoint_path}]")

    ds = StateTrackingDataset("sample_data/dataset/stress_gap_512.jsonl.gz")
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)
    batch = next(iter(loader))
    input_ids = batch["input_ids"].to(device)

    model = load_model(checkpoint_path)
    deltaA = extract_decay(model, input_ids)

    cumprod_per_example = torch.cumprod(deltaA, dim=1)
    mean_cumulative_retention = cumprod_per_example.mean(dim=(0, 2, 3))
    mean_step_decay = deltaA.mean(dim=(0, 2, 3))

    print("Typical per-step decay factor A-bar (not cumulative):")
    for t in [0, 1, 10, 50, 128, 300, 500, 510]:
        print(f"  t={t:4d}: A-bar ~ {mean_step_decay[t].item():.6f}")

    print()
    print("Cumulative retained fraction of a signal written at t=0, by later timestep:")
    for t in [0, 10, 50, 100, 128, 200, 300, 400, 500, 510, 511]:
        if t < mean_cumulative_retention.size(0):
            print(f"  t={t:4d}: retained ~ {mean_cumulative_retention[t].item():.8f}")


if __name__ == "__main__":
    main()
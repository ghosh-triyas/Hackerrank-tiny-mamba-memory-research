import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
BATCH_SIZE = 16
LR = 0.001
NUM_EPOCHS = 30
HIDDEN = 64


def build_mlp_head_model():
    model = StateTracker()
    d_model = model.head.in_features
    n_classes = model.head.out_features
    model.head = nn.Sequential(
        nn.Linear(d_model, HIDDEN),
        nn.GELU(),
        nn.Linear(HIDDEN, n_classes),
    )
    return model


def compute_loss(logits, targets):
    return F.cross_entropy(logits.reshape(-1, 5), targets.reshape(-1), ignore_index=-100)


def compute_accuracy(logits, targets):
    preds = logits.argmax(dim=-1)
    mask = targets != -100
    correct = (preds[mask] == targets[mask]).sum().item()
    total = mask.sum().item()
    return correct, total


def run_epoch(model, loader, optimizer=None):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()
    total_loss, total_correct, total_count = 0.0, 0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        with torch.set_grad_enabled(train_mode):
            logits = model(input_ids)
            loss = compute_loss(logits, targets)
            if train_mode:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        correct, count = compute_accuracy(logits, targets)
        total_loss += loss.item() * count
        total_correct += correct
        total_count += count
    return total_loss / total_count, total_correct / total_count


def evaluate_stress_gap(model, path="sample_data/dataset/stress_gap_512.jsonl.gz"):
    ds = StateTrackingDataset(path)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_batch)
    model.eval()
    correct_511, total_511, correct_all, total_all = 0, 0, 0, 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            targets = batch["targets"].to(device)
            logits = model(input_ids)
            preds = logits.argmax(dim=-1)
            mask = targets != -100
            correct_all += (preds[mask] == targets[mask]).sum().item()
            total_all += mask.sum().item()
            for i in range(input_ids.size(0)):
                gap = batch["probe_gap"][i]
                idx = batch["probe_index"][i]
                if gap == 511:
                    correct_511 += int(preds[i, idx].item() == targets[i, idx].item())
                    total_511 += 1
    print(f"stress_gap_512 overall accuracy: {correct_all/total_all:.4f} ({total_all} positions)")
    print(f"stress_gap_512 probe_gap=511 accuracy: {correct_511/total_511:.4f} ({total_511} examples)")


def main():
    train_ds = StateTrackingDataset("sample_data/dataset/train.jsonl.gz")
    val_ds = StateTrackingDataset("sample_data/dataset/val.jsonl.gz")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)

    model = build_mlp_head_model().to(device)
    optimizer = AdamW(model.parameters(), lr=LR)
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader)
        print(f"epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")

    torch.save(model.state_dict(), "checkpoints/mlp_head.pt")
    evaluate_stress_gap(model)


if __name__ == "__main__":
    main()
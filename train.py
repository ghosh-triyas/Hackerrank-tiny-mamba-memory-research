import torch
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


def compute_loss(logits, targets):
    # logits: (batch, time, 5)   targets: (batch, time)
    return F.cross_entropy(logits.reshape(-1, 5), targets.reshape(-1), ignore_index=-100)


def compute_accuracy(logits, targets):
    preds = logits.argmax(dim=-1)          # (batch, time)
    mask = targets != -100                 # only score real QUERY positions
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
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        correct, count = compute_accuracy(logits, targets)
        total_loss += loss.item() * count
        total_correct += correct
        total_count += count

    return total_loss / total_count, total_correct / total_count


def main():
    train_ds = StateTrackingDataset("sample_data/dataset/train.jsonl.gz")
    val_ds = StateTrackingDataset("sample_data/dataset/val.jsonl.gz")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)

    model = StateTracker().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"total parameters: {n_params}")
    for name, p in model.named_parameters():
        print(f"{name}: {tuple(p.shape)} -> {p.numel()}")
    print(f"total: {n_params}")    
    optimizer = AdamW(model.parameters(), lr=LR)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader)

        print(f"epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.4f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.4f}")

    torch.save(model.state_dict(), "checkpoints/baseline.pt")
    print("saved checkpoints/baseline.pt")


if __name__ == "__main__":
    main()
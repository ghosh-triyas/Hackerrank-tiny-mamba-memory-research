import sys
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


def compute_task_loss(logits, targets):
    return F.cross_entropy(logits.reshape(-1, 5), targets.reshape(-1), ignore_index=-100)


def compute_accuracy(logits, targets):
    preds = logits.argmax(dim=-1)
    mask = targets != -100
    correct = (preds[mask] == targets[mask]).sum().item()
    total = mask.sum().item()
    return correct, total


def compute_aux_loss(delta_raw, input_ids, lengths, A_log, pad_token_id=0):
    delta = F.softplus(delta_raw)
    A = -torch.exp(A_log.float())
    deltaA = torch.exp(torch.einsum('bld,dn->bldn', delta, A))
    forgetting = 1.0 - deltaA

    b, l = input_ids.shape
    positions = torch.arange(l, device=input_ids.device).unsqueeze(0)
    valid = positions < lengths.unsqueeze(1)
    is_noop = (input_ids == pad_token_id) & valid

    mask = is_noop.unsqueeze(-1).unsqueeze(-1).expand_as(forgetting)
    if mask.any():
        return forgetting[mask].mean(), int(is_noop.sum().item())
    return torch.tensor(0.0, device=input_ids.device), 0


def run_epoch(model, loader, mixer, captured, optimizer=None, lam=0.05):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()

    total_task_loss, total_aux_loss, total_correct, total_count, total_noop = 0.0, 0.0, 0, 0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        lengths = batch["lengths"].to(device)

        with torch.set_grad_enabled(train_mode):
            logits = model(input_ids)
            task_loss = compute_task_loss(logits, targets)
            aux_loss, n_noop = compute_aux_loss(captured["delta_raw"], input_ids, lengths, mixer.A_log)
            loss = task_loss + lam * aux_loss
            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        correct, count = compute_accuracy(logits, targets)
        total_task_loss += task_loss.item() * count
        total_aux_loss += aux_loss.item() * max(n_noop, 1)
        total_correct += correct
        total_count += count
        total_noop += n_noop

    return (total_task_loss / total_count, total_aux_loss / max(total_noop, 1), total_correct / total_count)


def main():
    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    lam_tag = str(lam).replace(".", "p")
    checkpoint_path = f"checkpoints/adaptive_retention_lam{lam_tag}.pt"

    train_ds = StateTrackingDataset("sample_data/dataset/train.jsonl.gz")
    val_ds = StateTrackingDataset("sample_data/dataset/val.jsonl.gz")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)

    model = StateTracker().to(device)
    mixer = model.backbone.layers[0].mixer

    captured = {}
    def hook(module, inputs, output):
        captured["delta_raw"] = output
    mixer.dt_proj.register_forward_hook(hook)

    optimizer = AdamW(model.parameters(), lr=LR)

    print(f"lambda = {lam}  ->  will save to {checkpoint_path}")
    for epoch in range(1, NUM_EPOCHS + 1):
        train_task, train_aux, train_acc = run_epoch(model, train_loader, mixer, captured, optimizer, lam=lam)
        val_task, val_aux, val_acc = run_epoch(model, val_loader, mixer, captured, lam=lam)
        print(f"epoch {epoch:2d} | train task_loss {train_task:.4f} aux(1-A) {train_aux:.4f} acc {train_acc:.4f} "
              f"| val task_loss {val_task:.4f} aux(1-A) {val_aux:.4f} acc {val_acc:.4f}")

    torch.save(model.state_dict(), checkpoint_path)
    print(f"saved {checkpoint_path}")


if __name__ == "__main__":
    main()
    
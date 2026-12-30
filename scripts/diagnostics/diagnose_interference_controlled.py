import sys
import torch

from model.state_tracker import StateTracker
from generate_dataset import KEYS, NUM_VALUES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

SEQ_LEN = 512


def set_token(key, val):
    key_idx = KEYS.index(key)
    return 1 + key_idx * NUM_VALUES + (val - 1)


def query_token(key):
    key_idx = KEYS.index(key)
    return 33 + key_idx


def build_sequence(focus_key, filler_key):
    """SET(focus_key, v) at t=0, QUERY(focus_key) at t=SEQ_LEN-1. Every filler position
    is either NOOP (filler_key=None) or SET(filler_key, random value). Returns
    (token_ids, true_answer) -- true_answer is trivially v, since nothing else ever
    touches focus_key before the query."""
    focus_val = torch.randint(1, NUM_VALUES + 1, (1,)).item()
    tokens = [set_token(focus_key, focus_val)]
    for _ in range(SEQ_LEN - 2):
        if filler_key is None:
            tokens.append(0)
        else:
            filler_val = torch.randint(1, NUM_VALUES + 1, (1,)).item()
            tokens.append(set_token(filler_key, filler_val))
    tokens.append(query_token(focus_key))
    return tokens, focus_val


def load_model(checkpoint_path):
    model = StateTracker().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def run_condition(model, focus_key, filler_key, n_sequences):
    all_tokens, true_answers = [], []
    for _ in range(n_sequences):
        tokens, answer = build_sequence(focus_key, filler_key)
        all_tokens.append(tokens)
        true_answers.append(answer)

    input_ids = torch.tensor(all_tokens, dtype=torch.long, device=device)
    logits = model(input_ids)
    preds = logits[:, -1, :].argmax(dim=-1)
    true = torch.tensor(true_answers, device=device)
    return (preds == true).sum().item() / n_sequences


def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/baseline.pt"
    model = load_model(checkpoint_path)

    conditions = [
        ("D", None, 150),   # pure decay, zero interference -- ceiling reference
        ("D", "E", 150),    # D's best-separated partner (cos_sim 0.868)
        ("D", "B", 150),    # D's most entangled partner in the whole matrix (cos_sim 0.987)
        ("B", None, 150),
        ("B", "E", 150),    # B's best-separated partner (cos_sim 0.876)
        ("B", "D", 150),    # same entangled pair, reversed roles
    ]

    print(f"[{checkpoint_path}]")
    print(f"{SEQ_LEN}-length sequences, every filler position forced to one key:")
    print()
    for focus_key, filler_key, n in conditions:
        acc = run_condition(model, focus_key, filler_key, n)
        label = "NOOP-only" if filler_key is None else f"filler={filler_key}"
        print(f"  focus={focus_key}  {label:12s}  accuracy={acc:.3f}  n={n}")


if __name__ == "__main__":
    main()
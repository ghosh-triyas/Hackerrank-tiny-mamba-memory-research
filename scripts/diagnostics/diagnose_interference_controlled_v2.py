import sys
import torch

from model.state_tracker import StateTracker
from generate_dataset import KEYS, NUM_VALUES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

SEQ_LEN = 512
P_NOOP, P_SET, P_QUERY = 0.5017, 0.3202, 0.1781   # matches the real stress_gap_512 filler mix


def set_token(key, val):
    key_idx = KEYS.index(key)
    return 1 + key_idx * NUM_VALUES + (val - 1)


def query_token(key):
    key_idx = KEYS.index(key)
    return 33 + key_idx


def build_sequence(focus_key, filler_key):
    """Keeps the real filler token-type proportions, but every SET/QUERY among the
    filler targets filler_key specifically -- isolating which key gets the non-focus
    traffic without changing the sequence's overall statistical structure."""
    focus_val = torch.randint(1, NUM_VALUES + 1, (1,)).item()
    tokens = [set_token(focus_key, focus_val)]
    for _ in range(SEQ_LEN - 2):
        if filler_key is None:
            tokens.append(0)
            continue
        r = torch.rand(1).item()
        if r < P_NOOP:
            tokens.append(0)
        elif r < P_NOOP + P_SET:
            filler_val = torch.randint(1, NUM_VALUES + 1, (1,)).item()
            tokens.append(set_token(filler_key, filler_val))
        else:
            tokens.append(query_token(filler_key))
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
        ("D", None, 150),
        ("D", "E", 150),
        ("D", "B", 150),
        ("B", None, 150),
        ("B", "E", 150),
        ("B", "D", 150),
    ]

    print(f"[{checkpoint_path}]  realistic filler-type mix (NOOP/SET/QUERY matched to real data)")
    print()
    for focus_key, filler_key, n in conditions:
        acc = run_condition(model, focus_key, filler_key, n)
        label = "NOOP-only" if filler_key is None else f"filler={filler_key}"
        print(f"  focus={focus_key}  {label:12s}  accuracy={acc:.3f}  n={n}")


if __name__ == "__main__":
    main()
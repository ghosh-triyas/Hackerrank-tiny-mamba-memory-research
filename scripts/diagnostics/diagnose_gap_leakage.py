import torch
from torch.utils.data import DataLoader

from generate_dataset import KEYS, NUM_VALUES
from data.dataset import StateTrackingDataset, collate_batch
from model.state_tracker import StateTracker

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_token(token):
    if token == 0:
        return ("NOOP", None, None)
    if 1 <= token <= 32:
        offset = token - 1
        return ("SET", KEYS[offset // NUM_VALUES], offset % NUM_VALUES + 1)
    if 33 <= token <= 40:
        return ("QUERY", KEYS[token - 33], None)
    raise ValueError(f"unexpected token id: {token}")


def load_model():
    model = StateTracker().to(device)
    model.load_state_dict(torch.load("checkpoints/baseline.pt", map_location=device))
    model.eval()
    return model


@torch.no_grad()
def diagnose():
    model = load_model()
    ds = StateTrackingDataset("sample_data/dataset/stress_gap_512.jsonl.gz")
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_batch)

    total, correct, wrong_total = 0, 0, 0
    wm_set_1, wm_set_5 = 0, 0
    wm_qry_1, wm_qry_5 = 0, 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        preds = model(input_ids).argmax(dim=-1)

        for i in range(input_ids.size(0)):
            probe_idx = batch["probe_index"][i]
            if probe_idx is None:
                continue

            true_val = targets[i, probe_idx].item()
            pred_val = preds[i, probe_idx].item()
            total += 1
            if pred_val == true_val:
                correct += 1
                continue
            wrong_total += 1

            tokens_before = input_ids[i, :probe_idx].tolist()

            recent_set_vals, recent_query_answers = [], []
            for pos in range(len(tokens_before) - 1, -1, -1):
                op, key, val = decode_token(tokens_before[pos])
                if op == "SET" and len(recent_set_vals) < 5:
                    recent_set_vals.append(val)
                elif op == "QUERY" and len(recent_query_answers) < 5:
                    ans = targets[i, pos].item()
                    if ans not in (-100, 0):   # skip UNSET answers, keep baseline comparable
                        recent_query_answers.append(ans)
                if len(recent_set_vals) >= 5 and len(recent_query_answers) >= 5:
                    break

            if recent_set_vals:
                wm_set_1 += int(pred_val == recent_set_vals[0])
                wm_set_5 += int(pred_val in recent_set_vals)
            if recent_query_answers:
                wm_qry_1 += int(pred_val == recent_query_answers[0])
                wm_qry_5 += int(pred_val in recent_query_answers)

    print(f"Overall accuracy: {correct/total:.1%}  (n={total})")
    print(f"Among the {wrong_total} WRONG predictions:")
    print(f"  matches most recent irrelevant SET's value:            {wm_set_1/wrong_total:.1%}  (chance ≈ 25%)")
    print(f"  matches any of last 5 irrelevant SETs' values:         {wm_set_5/wrong_total:.1%}  (chance ≈ 76%)")
    print(f"  matches most recent OTHER query's TRUE answer:         {wm_qry_1/wrong_total:.1%}  (chance ≈ 25%)")
    print(f"  matches any of last 5 OTHER queries' TRUE answers:     {wm_qry_5/wrong_total:.1%}  (chance ≈ 76%)")


if __name__ == "__main__":
    diagnose()